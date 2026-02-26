# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT


from collections.abc import Callable

import numpy as np
import torch
import torch.nn as nn
from datasets import Dataset
from transformers import (
    BatchEncoding,
    DataCollatorForLanguageModeling,
    PreTrainedModel,
    PreTrainedTokenizer,
)

from paname.signal_extractor.base import LogitsEstimator, LossEstimator


HuggingfaceBatch = Dataset | dict
HuggingfaceBatchLoss = np.ndarray
HuggingfaceBatchLogits = np.ndarray
HuggingfaceBatchPerplexity = np.ndarray


class HuggingfaceLanguageModelingSignalExtractor(
    LossEstimator[HuggingfaceBatch, HuggingfaceBatchLoss], LogitsEstimator[HuggingfaceBatch, HuggingfaceBatchLogits]
):
    def __init__(
        self,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizer,
        mlm: bool = False,
        custom_preprocess_batch: Callable = None,  # type: ignore
        device: str = "auto",
    ):
        self.model = model
        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = device
        self.model.to(self.device)  # type: ignore
        # TODO multi gpu
        self.model.eval()
        self.criterion = nn.CrossEntropyLoss()
        self.mlm = mlm
        self.tokenizer = tokenizer
        self.data_collator = DataCollatorForLanguageModeling(self.tokenizer, mlm=mlm)

        self.custom_preprocess_batch = custom_preprocess_batch

    def _preprocess(self, batch: HuggingfaceBatch) -> BatchEncoding:
        """
        Choose wether to use a custom preprocess function sent by users
        or the default preprocess function.

        :param batch: a batch containing a `text` key
        :type batch: HuggingfaceBatch
        :return: tokenized and collated batch
        :rtype: BatchEncoding
        """
        if self.custom_preprocess_batch:
            return self.custom_preprocess_batch(batch)
        else:
            return self._preprocess_batch(batch)

    def _preprocess_batch(self, batch: HuggingfaceBatch) -> BatchEncoding:
        """
        Preprocessing function that transforms a batch of texts into tokenized
        and collated data.

        :param batch: a batch containing a `text` key
        :type batch: HuggingfaceBatch
        :return: tokenized and collated batch
        :rtype: BatchEncoding
        """
        texts = batch["text"]
        if not isinstance(texts, list):
            texts = list(texts)  # useful when a Dataset is used as batch

        result = self.tokenizer(texts, truncation=True, padding=True, max_length=self.tokenizer.model_max_length)

        result_collated = self.data_collator(result["input_ids"])
        for key in result_collated:
            result[key] = result_collated[key]

        return result

    def get_loss(self, batch: HuggingfaceBatch) -> HuggingfaceBatchLoss:
        """
        Standardized access to the loss.

        :param batch: a batch containing a `text` column
        :type batch: HuggingfaceBatch
        :return: loss (self.criterion) for each individual sequence in the input batch
        :rtype: HuggingfaceBatchLoss
        """
        preprocessed_batch = self._preprocess(batch)
        x = preprocessed_batch["input_ids"].to(self.device)  # type: ignore
        y = preprocessed_batch["labels"].to(self.device)  # type: ignore
        attention_mask = torch.tensor(preprocessed_batch["attention_mask"], device=self.device)

        # forward pass
        with torch.no_grad():
            output = self.model(input_ids=x, attention_mask=attention_mask)
            y_hat = output["logits"]

        if not self.mlm:
            # Shift for causal prediction setup
            y_hat = y_hat[..., :-1, :].contiguous()
            y = y[..., 1:].contiguous()

        losses = []
        for i in range(x.size(0)):
            loss_sample = self.criterion(y_hat[i], y[i])
            losses.append(loss_sample.detach().item())

        return np.array(losses, dtype=np.float32)

    def get_logits(self, batch: HuggingfaceBatch) -> HuggingfaceBatchLogits:
        """
        Standardized access to the logits.

        :param batch: a batch containing a `text` column
        :type batch: HuggingfaceBatch
        :return: logits of the model for each token in the input batch
        :rtype: HuggingfaceBatchLogits
        """
        preprocessed_batch = self._preprocess(batch)

        x = preprocessed_batch["input_ids"].to(self.device)  # type: ignore
        attention_mask = torch.tensor(preprocessed_batch["attention_mask"], device=self.device)

        # forward pass
        with torch.no_grad():
            output = self.model(input_ids=x, attention_mask=attention_mask)

        return output["logits"].cpu().detach().numpy()

    def get_perplexity(self, batch: HuggingfaceBatch, stride: int = 512) -> HuggingfaceBatchPerplexity:
        """
        Standardized access to the perplexity for one sequence.
        See: https://huggingface.co/docs/transformers/perplexity

        :param batch: input batch made of input_ids, labels and attention_mask.
        :type batch: HuggingfaceBatch
        :param stride: Size of the context window, must be less than self.model's context length.
        :type batch: HuggingfaceBatch
        :return: perplexity for each individual sequence in the input batch.
        :rtype: HuggingfaceBatchPerplexity
        """
        if self.mlm:
            raise ValueError(
                "Perplexity applies specifically to causal language models\
                and is not well defined for masked language models like BERT."
            )

        preprocessed_batch = self._preprocess(batch)

        batch_size = preprocessed_batch["input_ids"].shape[0]  # type: ignore

        perplexities = np.zeros(batch_size)

        for i in range(batch_size):

            seq_len = preprocessed_batch["input_ids"][i].shape[0]  # type: ignore

            nll_sum = 0.0
            n_tokens = 0
            prev_end_loc = 0
            for begin_loc in range(0, seq_len, stride):
                end_loc = min(begin_loc + self.tokenizer.model_max_length, seq_len)
                trg_len = end_loc - prev_end_loc  # may be different from stride on last loop
                input_ids = preprocessed_batch["input_ids"][i].unsqueeze(0).to(self.device)  # type: ignore
                input_ids = input_ids[:, begin_loc:end_loc]
                attention_mask = torch.tensor(
                    preprocessed_batch["attention_mask"][i], device=self.device  # type: ignore
                )
                attention_mask = attention_mask[begin_loc:end_loc]

                target_ids = input_ids.clone()
                target_ids[:, :-trg_len] = -100
                # padding tokens are excluded from the loss computation
                target_ids[target_ids == self.tokenizer.pad_token_id] = -100

                with torch.no_grad():
                    outputs = self.model(input_ids, attention_mask=attention_mask, labels=target_ids)

                    # loss is calculated using CrossEntropyLoss which averages over valid labels
                    # N.B. the model only calculates loss over trg_len - 1 labels, because it internally shifts the
                    # labels to the left by 1.
                    neg_log_likelihood = outputs.loss

                # Accumulate the total negative log-likelihood and the total number of tokens
                num_valid_tokens = (target_ids != -100).sum().item()  # number of valid tokens in target_ids
                # subtract target_ids size due to internal label shift
                num_loss_tokens = num_valid_tokens - target_ids.size(0)
                nll_sum += neg_log_likelihood * num_loss_tokens
                n_tokens += num_loss_tokens

                prev_end_loc = end_loc
                if end_loc == seq_len:
                    break

            avg_nll = nll_sum / n_tokens
            # average negative log-likelihood per token

            perplexities[i] = torch.exp(avg_nll).squeeze().cpu().detach().numpy()  # type: ignore

        return perplexities
