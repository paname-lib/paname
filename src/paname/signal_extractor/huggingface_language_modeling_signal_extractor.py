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
    BertForMaskedLM,
    DataCollatorForLanguageModeling,
    DistilBertForMaskedLM,
    PreTrainedModel,
    PreTrainedTokenizer,
    RobertaForMaskedLM,
)

from paname.signal_extractor.base import LogitsEstimator, LossEstimator


HuggingfaceBatch = Dataset | dict
HuggingfaceBatchLoss = np.ndarray
HuggingfaceBatchLogits = np.ndarray
HuggingfaceBatchEmbeddings = np.ndarray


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

    def get_embeddings(self, batch: HuggingfaceBatch) -> HuggingfaceBatchEmbeddings:
        """
        Standardized access to the embeddings.

        :param batch: a batch containing a `text` column
        :type batch: HuggingfaceBatch
        :return: embedding of the model for each token in the input batch
        :rtype: HuggingfaceBatchEmbeddings
        """

        # TODO faire mieux: ajouter des modeles ou trouver une généralisation ?
        if isinstance(self.model, BertForMaskedLM):
            model_embed = self.model.bert.embeddings
        elif isinstance(self.model, DistilBertForMaskedLM):
            model_embed = self.model.distilbert.embeddings
        elif isinstance(self.model, RobertaForMaskedLM):
            model_embed = self.model.roberta.embeddings
        else:
            raise NotImplementedError(f"Cannot access embeddings for type {type(self.model)}!")

        preprocessed_batch = self._preprocess(batch)
        x = preprocessed_batch["input_ids"].to(self.device)  # type: ignore

        embeddings = model_embed(x)

        return embeddings.cpu().detach().numpy()
