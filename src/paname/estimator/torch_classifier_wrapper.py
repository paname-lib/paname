# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT


import numpy as np
import torch

from paname.estimator.base import LogitsEstimator, LossEstimator, PredEstimator


TorchBatch = tuple[torch.Tensor, torch.Tensor]
TorchBatchLoss = np.ndarray
TorchBatchLogits = np.ndarray
TorchBatchPred = np.ndarray


class TorchClassifierWrapper(
    LossEstimator[TorchBatch, TorchBatchLoss],
    LogitsEstimator[TorchBatch, TorchBatchLogits],
    PredEstimator[TorchBatch, TorchBatchPred],
):
    def __init__(self, model: torch.nn.Module, criterion: torch.nn.Module):
        self.model = model
        self.model.eval()
        self.criterion = criterion
        # TODO no device for now

    def get_loss(self, batch: TorchBatch) -> TorchBatchLoss:
        """
        Standardized access to the loss

        :param batch: input batch made of features and labels
        :type batch: TorchBatch
        :return: loss (self.criterion) for each individual item (features) in the input batch
        :rtype: TorchBatchLoss
        """
        x, y = batch
        with torch.no_grad():
            out = self.model(x)
            losses = self.criterion(out, y)
        return losses.cpu().detach().numpy()

    def get_logits(self, batch: TorchBatch) -> TorchBatchLogits:
        """
        Standardized access to the logits

        :param batch: input batch made of features and labels
        :type batch: TorchBatch
        :return: logits of the model for each feature in the input batch
        :rtype: TorchBatchLogits
        """
        x, _ = batch
        with torch.no_grad():
            out = self.model(x)
        return out.cpu().detach().numpy()

    def get_predictions(self, batch: TorchBatch, **kwargs) -> TorchBatchPred:
        x, _ = batch

        with torch.no_grad():
            out = self.model(x)
            # TODO : here, prediction = max probability index: do we want to provide to make it more configurable?
            _, predicted = torch.max(out.data, 1)
        return predicted.cpu().detach().numpy()
