# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT


import numpy as np
import torch
import torch.nn as nn
from datasets import Dataset
from datasets.formatting.formatting import LazyBatch
from transformers import (
    BatchEncoding,
    DataCollatorForLanguageModeling,
    PreTrainedModel,
    PreTrainedTokenizer,
)

from paname.signal_extractor.base import LogitsEstimator, LossEstimator


HuggingfaceBatch = Dataset
HuggingfaceBatchLoss = np.ndarray
HuggingfaceBatchLogits = np.ndarray
HuggingfaceBatchPerplexity = np.ndarray


class HuggingfaceLanguageModelingSignalExtractor(
    LossEstimator[HuggingfaceBatch, HuggingfaceBatchLoss], LogitsEstimator[HuggingfaceBatch, HuggingfaceBatchLogits]
):
    def __init__(self, model: PreTrainedModel, tokenizer: PreTrainedTokenizer, mlm: bool = False, device: str = "auto"):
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

    def _preprocessing(self, examples: LazyBatch) -> BatchEncoding:
        """
        Preprocessing function that transforms a batch of text into tokenized
        and collated data. Is meant to be used with the map function of a
        Dataset with `batched=True`.

        :param examples: input batch made of text
        :type examples: LazyBatch
        :return: tokenized and collated batch
        :rtype: BatchEncoding
        """
        result = self.tokenizer(
            examples["text"], truncation=True, padding=True, max_length=self.tokenizer.model_max_length
        )
        result_collated = self.data_collator(result["input_ids"])
        for key in result_collated:
            result[key] = result_collated[key]
        return result

    def get_loss(self, batch: HuggingfaceBatch) -> HuggingfaceBatchLoss:
        """
        Standardized access to the loss.

        :param batch: a batch containing a `text` column.
        :type batch: HuggingfaceBatch
        :return: loss (self.criterion) for each individual sequence in the input batch
        :rtype: HuggingfaceBatchLoss
        """
        batch = batch.map(self._preprocessing, batched=True)

        x = torch.tensor(batch["input_ids"], device=self.device)
        y = torch.tensor(batch["labels"], device=self.device)
        attention_mask = torch.tensor(batch["attention_mask"], device=self.device)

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

        :param batch: a batch containing a `text` column.
        :type batch: HuggingfaceBatch
        :return: logits of the model for each token in the input batch
        :rtype: HuggingfaceBatchLogits
        """
        batch = batch.map(self._preprocessing, batched=True)

        x = torch.tensor(batch["input_ids"], device=self.device)
        attention_mask = torch.tensor(batch["attention_mask"], device=self.device)

        # forward pass
        with torch.no_grad():
            output = self.model(input_ids=x, attention_mask=attention_mask)

        return output["logits"].cpu().detach().numpy()
