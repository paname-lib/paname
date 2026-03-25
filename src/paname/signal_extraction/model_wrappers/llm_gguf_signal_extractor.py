# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

"""
Signal Extraction for LLM loaded through GGUF files.
"""

from typing import Callable, Optional

import numpy as np
import torch
import torch.nn as nn
from datasets import Dataset
from llama_cpp import Llama

from paname.signal_extractor.base import LogitsEstimator, LossEstimator


GGUFBatch = Dataset | dict  # the batch must contain a "test" key
GGUFBatchLogits = tuple[np.ndarray, np.ndarray]  # (logits batch, attention mask)
GGUFBatchCausalProbs = np.ndarray  # padded logprobs for each input data
GGUFTokenizedBatch = tuple[np.ndarray, np.ndarray]


class GGUFSignalExtractor(LogitsEstimator[GGUFBatch, GGUFBatchLogits], LossEstimator[GGUFBatch, GGUFBatchCausalProbs]):

    def __init__(
        self,
        model_path: str,
        n_ctx: int,
        n_batch: int,
        n_threads: int,
        n_gpu_layers: int = -1,
        encoding: str = "utf-8",
        custom_preprocess_batch: Optional[Callable[[GGUFBatch], GGUFTokenizedBatch]] = None,
    ):
        self.custom_preprocess_batch: Optional[Callable[[GGUFBatch], GGUFTokenizedBatch]] = custom_preprocess_batch

        self.llm = Llama(
            model_path=model_path,
            n_ctx=n_ctx,
            n_batch=n_batch,
            n_threads=n_threads,
            n_gpu_layers=n_gpu_layers,
            logits_all=True,
        )

        self.IGNORE_INDEX = self.llm.token_eos()  # padding token
        self.criterion = nn.CrossEntropyLoss(reduction="none", ignore_index=self.IGNORE_INDEX)
        self.encoding = encoding

    def _preprocess_batch(self, batch: GGUFBatch) -> GGUFTokenizedBatch:
        """Preprocessing function that transforms a batch of texts into tokenized and collated data.

        Parameters
        ----------

        batch : GGUFBatch
            A batch containing a `text` key.

        Returns
        -------

        result : GGUFTokenizedBatch
            Tokenized and collated batch and its computed attention mask.
        """
        if self.custom_preprocess_batch:
            return self.custom_preprocess_batch(batch)

        texts = batch["text"]
        if not isinstance(texts, list):
            texts = list(texts)  # useful when a Dataset is used as batch

        # tokenizing prompts
        tokenized_prompts = []
        for text in texts:
            tmp_result = self.llm.tokenize(text.encode(self.encoding))
            tokenized_prompts.append(tmp_result[: self.llm.n_ctx()])

        max_length = np.max([len(tokenized_prompt) for tokenized_prompt in tokenized_prompts])

        # padding and attention mask
        attention_mask = np.zeros(shape=(len(tokenized_prompts), max_length))  # (len(tokenized_prompts), max_length)

        for i, tokens in enumerate(tokenized_prompts):
            attention_mask[i, : len(tokens)] = 1
            tokenized_prompts[i] = tokens + [self.IGNORE_INDEX] * (max_length - len(tokens))

        batched_tokenized_prompts = np.asarray(tokenized_prompts)  # (len(tokenized_prompts), max_length)
        return (batched_tokenized_prompts, attention_mask)

    def get_logits(self, batch: GGUFBatch) -> GGUFBatchLogits:
        """Standardized access to the logits. Truncates the inputs.

        Parameters
        ----------

        batch : GGUFBatch
            A batch containing a `text` column.

        Returns
        -------

        logits : GGUFBatchLogits
            Logits of the model for each token in the input batch.
        """
        (batched_tokenized_prompts, attention_mask) = self._preprocess_batch(batch)

        output = []
        for tokens, attention_mask in batched_tokenized_prompts:
            self.llm.eval(tokens)
            output.append(self.llm._scores[: len(tokens)])

        output = np.asanyarray(output)  # (batched_tokenized_prompts.shape, self.llm.n_vocab())

        return (np.asarray(output), attention_mask)

    def get_causal_probs(self, batch: GGUFBatch) -> GGUFBatchCausalProbs:
        """Standardized access to the loss with scalable logits with respect to a temperature hyperparameter.
        Mainly used to compute perplexity. Truncates the inputs.

        Parameters
        ----------

        batch : GGUFBatch
            A batch containing a `text` column.

        temperature : int, default=1.0
            An float corresponding to the temperature hyperparameter.

        Returns
        -------

        losses : GGUFBatchCausalProbs
            Loss (self.criterion) for each individual sequence in the input batch.
        """

        (batched_tokenized_prompts, attention_masks) = self._preprocess_batch(batch)

        loss_mask = (attention_masks[:, 1:] - 1) * 100  # add default value of -100 to padded tokens

        causal_probs = []

        for tokens, attention_mask in zip(batched_tokenized_prompts, attention_masks):
            tmp_causal_probs = []
            self.llm.eval(tokens[: np.sum(attention_mask)])
            logits = torch.tensor(self.llm._scores[: len(tokens)])

            tokens_tensor = torch.tensor(tokens).unsqueeze(0)
            y_hat = logits[:-1, :]
            y = tokens_tensor[0, 1:]

            tmp_causal_probs = self.criterion(y_hat, y)
            causal_probs.append(tmp_causal_probs)

        causal_probs = np.asarray(causal_probs, dtype=np.float32) + loss_mask
        return causal_probs
