# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT


from collections.abc import Sequence

import numpy as np
import torch
from jaxtyping import Float

from paname.estimator.base import LossEstimator


TorchBatchT = tuple[torch.Tensor, torch.Tensor]
TorchBatchLossT = Sequence[float]


TorchBatchLogits = Float[np.ndarray, "sample logits"]


class TorchLossEstimator(LossEstimator):
    def __init__(self, model: torch.nn.Module, optimizer: torch.optim.Optimizer, criterion):
        self.model = model

        self.optimizer = optimizer
        self.criterion = criterion

    def get_loss(self, batch: TorchBatchT) -> TorchBatchLossT:
        """
        Standardized access to the loss

        :param self:
        :param batch: input batch, features x and labels y
        """
        x, y = batch
        out = self.model(x)

        losses = self.criterion(out, y)
        return losses

    def get_logits(self, batch: TorchBatchT) -> TorchBatchLogits:
        """
        Standardized access to the logits

        :param self: Description
        :param batch: input batch, features x and labels y
        """
        x, _ = batch
        return self.model(x)
