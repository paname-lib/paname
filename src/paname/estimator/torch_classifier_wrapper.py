# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT


from collections.abc import Sequence

import numpy as np
import torch

from paname.estimator.base import LogitsEstimator, LossEstimator


TorchBatch = tuple[torch.Tensor, torch.Tensor]
TorchBatchLoss = Sequence[float]
TorchBatchLogits = np.ndarray
TorchBatchLossGradients = dict[str, np.ndarray]
TorchBatchActivations = dict[str, np.ndarray]
TorchBatchPrediction = list[int]  # TODO for now classes are int only


class TorchClassifierWrapper(LossEstimator[TorchBatch, TorchBatchLoss], LogitsEstimator[TorchBatch, TorchBatchLogits]):
    def __init__(self, model: torch.nn.Module, criterion: torch.nn.Module):
        self.model = model
        self.model.eval()
        self.criterion = criterion
        # TODO no device for now

    def get_loss(self, batch: TorchBatch) -> TorchBatchLoss:
        """
        Standardized access to the loss

        :param batch: input batch made of features and labels
        :type batch: TorchBatchT
        :return: loss (self.criterion) for each individual item (features) in the input batch
        :rtype: TorchBatchLossT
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
        :type batch: TorchBatchT
        :return: logits of the model for each feature in the input batch
        :rtype: TorchBatchLogits
        """
        x, _ = batch
        with torch.no_grad():
            out = self.model(x)
        return out.cpu().detach().numpy()

    def get_prediction(self, batch: TorchBatch) -> TorchBatchPrediction:
        raise NotImplementedError

    def get_loss_gradients(self, batch: TorchBatch) -> TorchBatchLossGradients:
        """See for ref
        https://github.com/Trusted-AI/adversarial-robustness-toolbox/blob/main/art/estimators/classification/pytorch.py
        """
        raise NotImplementedError

    def get_activations(self, batch: TorchBatch) -> TorchBatchActivations:
        """See for ref
        https://github.com/Trusted-AI/adversarial-robustness-toolbox/blob/main/art/estimators/classification/pytorch.py
        """
        raise NotImplementedError
