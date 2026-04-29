# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""
Signal Extraction for LLM loaded through GGUF files.
"""

from typing import Callable

import numpy as np
from datasets import Dataset
from llama_cpp import Llama

from paname.signal_extraction.model_wrappers.base import CausalProbsModelWrapper, LogitsModelWrapper, LossModelWrapper


GGUFBatch = Dataset | dict  # the batch must contain a "text" column
GGUFBatchLoss = np.ndarray  # 1D array containing the loss of each input sequence
GGUFBatchCausalProbs = list[np.ndarray]  # causal logprobs for each input sequence (not padded)
GGUFTokenizedBatch = list[list[int]]  # token ids per string input sequence(not padded)
GGUFBatchLogits = list[list[list[float]]]  # list of logits for each input sequence


class GGUFSignalExtractor(
    LossModelWrapper[GGUFBatch, GGUFBatchLoss],
    CausalProbsModelWrapper[GGUFBatch, GGUFBatchCausalProbs],
    LogitsModelWrapper[GGUFBatch, GGUFBatchLogits],
):
    """
    Signal extractor for GGUF-based language models.

    Provides access to logits, causal log-probabilities, and loss for a batch
    of input prompts using a llama.cpp backend.

    Parameters
    ----------
    model_path : str
        Path to the GGUF model file.

    n_ctx : int
        Maximum context length (in tokens).

    n_batch : int
        Batch size used for inference.

    n_threads : int
        Number of CPU threads.

    n_gpu_layers : int, optional
        Number of layers to offload to GPU (-1 for all, if supported).

    encoding : str, optional
        Text encoding used for inputs.

    custom_preprocess_batch : callable, optional
        Function to override default batch preprocessing.
    """

    def __init__(
        self,
        model_path: str,
        n_ctx: int,
        n_batch: int,
        n_threads: int,
        n_gpu_layers: int = -1,
        encoding: str = "utf-8",
        custom_preprocess_batch: Callable[[GGUFBatch], GGUFTokenizedBatch] | None = None,
    ):
        self.custom_preprocess_batch: Callable[[GGUFBatch], GGUFTokenizedBatch] | None = custom_preprocess_batch

        self.llm = Llama(
            model_path=model_path,
            n_ctx=n_ctx,
            n_batch=max(n_batch, n_ctx),
            n_threads=n_threads,
            n_gpu_layers=n_gpu_layers,
            logits_all=True,
            flash_attn=True,
        )

        self.encoding = encoding

    def _preprocess_batch(self, batch: GGUFBatch) -> GGUFTokenizedBatch:
        """
        Preprocessing function that transforms a batch of texts into
        a list of tokenized input sequenes.
        If text input exceeds the context size, the input sequence is truncated.
        No padding is applied to the tokenized input sequences.

        Parameters
        ----------
        batch : GGUFBatch
            A batch containing a `text` key.

        Returns
        -------

        GGUFTokenizedBatch
            List of tokenized inputs.
        """
        if self.custom_preprocess_batch:
            return self.custom_preprocess_batch(batch)

        if isinstance(batch, Dataset):
            texts = batch["text"]
        elif isinstance(batch, dict):
            texts = batch.get("text", [])
        else:
            texts = batch

        if not isinstance(texts, list):
            texts = list(texts)  # useful when a Dataset is used as batch

        # tokenizing prompts
        tokenized_prompts = []
        for text in texts:
            tmp_result = self.llm.tokenize(text.encode(self.encoding))
            tokenized_prompts.append(tmp_result[: self.llm.n_ctx()])

        return tokenized_prompts

    def get_logits(self, batch: GGUFBatch) -> GGUFBatchLogits:
        """
        Standardized access to the logits. Truncates the inputs to the context size.

        Parameters
        ----------

        batch : GGUFBatch
            A batch containing a `text` column.

        Returns
        -------

        GGUFBatchLogits
            Logits of each tokenized input sequence of the batch.
        """
        tokenized_prompts = self._preprocess_batch(batch)

        output = []
        for tokens in tokenized_prompts:
            self.llm.eval(tokens)
            output.append(self.llm._scores[: len(tokens)].copy())
            self.llm.reset()

        return output  # for each input sequence, list of logits (self.llmm.n_vocab()) for each token

    def get_causal_probs(self, batch: GGUFBatch) -> GGUFBatchCausalProbs:
        """
        Standardized access to the causal logprobs.
        Mainly used to compute perplexity. Truncates the inputs to the context size.

        Parameters
        ----------

        batch : GGUFBatch
            A batch containing a `text` column.

        Returns
        -------

        GGUFBatchCausalProbs
            Loss for each individual sequence in the input batch.
        """

        batched_tokenized_prompts = self._preprocess_batch(batch)
        causal_probs =[]

        for tokens in batched_tokenized_prompts:
            self.llm.eval(tokens)

            # Extract raw logits (only up to the token predicting the last target)
            logits = self.llm._scores[: len(tokens) - 1].copy()
            target_tokens = tokens[1:]

            # Extract only the target logits
            seq_indices = np.arange(len(target_tokens))
            target_logits = logits[seq_indices, target_tokens]

            # Vectorized numerical log-softmax (Only over axis=-1)
            logits_maxs = np.amax(logits, axis=-1, keepdims=True)
            logits_maxs[~np.isfinite(logits_maxs)] = 0  # numerical stability
            
            exp_logits = np.exp(logits - logits_maxs)
            sum_exp = np.sum(exp_logits, axis=-1)
            log_sum_exp = np.squeeze(logits_maxs, axis=-1) + np.log(sum_exp)

            # Compute causal probs directly
            tmp_causal_probs = target_logits - log_sum_exp
            causal_probs.append(tmp_causal_probs.astype(float))
            
            self.llm.reset()

        return causal_probs

    def get_loss(self, batch: GGUFBatch) -> GGUFBatchLoss:
        """
        Compute the loss

        Parameters
        ----------
        batch : GGUFBatch
            A batch containing a `text` column.

        Returns
        -------
        np.ndarray
            A 1D NumPy array of shape (batch_size, 1) with losses.
        """
        logprobs_inputs = self.get_causal_probs(batch)
        return np.array([-np.nanmean(logprobs_input) for logprobs_input in logprobs_inputs])

    def close(self) -> None:
        """
        Close the Llama.cpp instance at then end of the signal extraction process.
        """
        self.llm.close()
