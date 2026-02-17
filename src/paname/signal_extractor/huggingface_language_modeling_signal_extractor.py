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
    BertForMaskedLM,
    DistilBertForMaskedLM,
    RobertaForMaskedLM,
)

from paname.signal_extractor.base import LogitsEstimator, LossEstimator


HuggingfaceBatch = Dataset
HuggingfaceBatchLoss = np.ndarray
HuggingfaceBatchLogits = np.ndarray
HuggingfaceBatchEmbeddings = np.ndarray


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

    def _preprocessing(self, batch: HuggingfaceBatch) -> HuggingfaceBatch | BatchEncoding:
        """
        Preprocessing function choosing wether to use the map function of the Dataset.
        If the dataset is big, the map function saves time. But if the preprocessing is 
        done on a small dataset the map function wastes time.

        TODO find the optimal threshold ? Let user choose ?

        :param batch: a batch containing a `text` column
        :type batch: HuggingfaceBatch
        :return: tokenized and collated batch
        :rtype: HuggingfaceBatch | BatchEncoding
        """
        if len(batch) == 1:
            batch = self._preprocess_batch(batch[0])
        else:
            batch.map(self._preprocess_batch, batched=False)
        
        return batch

    def _preprocess_batch(self, examples: LazyBatch, collate: bool = True) -> BatchEncoding:
        """
        Preprocessing function that transforms a batch of texts into tokenized
        and collated data.

        :param examples: a batch containing a `text` key
        :type examples: LazyBatch
        :param collate: wether or not to use self.data_collator on the batch
        :type collate: bool
        :return: tokenized and collated batch
        :rtype: BatchEncoding
        """
        texts = examples["text"]
        if isinstance(examples["text"], str):
            texts = [texts]

        result = self.tokenizer(
            texts, truncation=True, padding=True, max_length=self.tokenizer.model_max_length
        )
        if(collate):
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
        batch = self._preprocessing(batch)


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

        :param batch: a batch containing a `text` column
        :type batch: HuggingfaceBatch
        :return: logits of the model for each token in the input batch
        :rtype: HuggingfaceBatchLogits
        """
        batch = self._preprocessing(batch)

        x = torch.tensor(batch["input_ids"], device=self.device)
        attention_mask = torch.tensor(batch["attention_mask"], device=self.device)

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

        #TODO faire mieux: ajouter des modeles ou trouver une généralisation ?
        if isinstance(self.model, BertForMaskedLM):
            model_embed = self.model.bert.embeddings
        elif isinstance(self.model, DistilBertForMaskedLM):
            model_embed = self.model.distilbert.embeddings
        elif isinstance(self.model, RobertaForMaskedLM):
            model_embed = self.model.roberta.embeddings
        else:
            raise NotImplementedError(f"Cannot access embeddings for type {type(self.model)}!")

        batch = self._preprocessing(batch)

        x = torch.tensor(batch["input_ids"], device=self.device)
        embeddings = model_embed(x)

        return embeddings.cpu().detach().numpy()
