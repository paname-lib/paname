# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT


from typing import TypedDict

import numpy as np
import torch
import torch.nn as nn
from transformers import PreTrainedModel

from paname.signal_extractor.base import LabelEstimator, LogitsEstimator, LossEstimator


class HuggingfaceBatch(TypedDict):
    input_ids: torch.Tensor
    labels: torch.Tensor
    attention_mask: torch.Tensor


HuggingfaceBatchLoss = np.ndarray
HuggingfaceBatchLogits = np.ndarray
HuggingfaceBatchLabels = np.ndarray


class HuggingfaceLanguageModelingSignalExtractor(
    LossEstimator[HuggingfaceBatch, HuggingfaceBatchLoss],
    LogitsEstimator[HuggingfaceBatch, HuggingfaceBatchLogits],
    LabelEstimator[HuggingfaceBatch, HuggingfaceBatchLabels],
):
    def __init__(self, model: PreTrainedModel, mlm: bool = False, device: str = "auto"):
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

    def get_loss(self, batch: HuggingfaceBatch) -> HuggingfaceBatchLoss:
        """
        Standardized access to the loss

        :param batch: input batch made of input_ids, labels and attention_mask
        :type batch: HuggingfaceBatch
        :return: loss (self.criterion) for each individual item (features) in the input batch
        :rtype: HuggingfaceBatchLoss
        """
        x = batch.get("input_ids").to(self.device)
        y = batch.get("labels").to(self.device)
        attention_mask = batch.get("attention_mask").to(self.device)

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

    def get_labels(self, batch: HuggingfaceBatch) -> HuggingfaceBatchLabels:
        return batch.get("labels").cpu().detach().numpy()

    def get_logits(self, batch: HuggingfaceBatch) -> HuggingfaceBatchLogits:
        """
        Standardized access to the logits

        :param batch: input batch made of features and labels
        :type batch: HuggingfaceBatchLoss
        :return: logits of the model for each feature in the input batch
        :rtype: HuggingfaceBatchLogits
        """
        x = batch.get("input_ids").to(self.device)
        attention_mask = batch.get("attention_mask").to(self.device)

        # forward pass
        with torch.no_grad():
            output = self.model(input_ids=x, attention_mask=attention_mask)

        return output["logits"].cpu().detach().numpy()
