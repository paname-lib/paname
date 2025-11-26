# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

from typing import Any

import numpy as np
import torch
import torch.nn as nn

from paname.estimator.base_estimator import WrappedTargetModel
from paname.estimator.modelaccess_mixins import ClosedWeightsModelMixin


class PyTorchVisionEstimator(ClosedWeightsModelMixin, WrappedTargetModel):
    def __init__(self, model, preprocessing=None, loss_fn=None):
        self.model = model
        self.loss_fn = loss_fn if loss_fn is not None else nn.CrossEntropyLoss(reduction="none")
        self.device = next(model.parameters()).device
        self.preprocessing = preprocessing

    def _transform(self, x, y=None):
        if self.preprocessing is not None:
            return self.preprocessing(x, y)
        else:
            return x, y

    def _get_outputs(self, x) -> torch.Tensor:
        self.model.eval()
        with torch.no_grad():
            if isinstance(x, list):
                x = torch.stack(x)
            x = x.to(self.device)
            outputs = self.model(x)
            return outputs

    def get_loss(self, x, y=None) -> np.ndarray:

        outputs = self._get_outputs(x)
        if isinstance(y, list):
            y = torch.tensor(y)

        if y is not None:
            y = y.to(self.device)

        losses = self.loss_fn(outputs, y)
        return losses.cpu().numpy()

    def get_logits(self, x: Any) -> np.ndarray:
        x, _ = self._transform(x, None)
        outputs = self._get_outputs(x)
        return outputs.detach().cpu().numpy()

    def get_probabilities(self, x) -> np.ndarray:
        x, _ = self._transform(x, None)
        outputs = self.get_logits(x)
        return torch.softmax(torch.Tensor(outputs), dim=1).detach().cpu().numpy()
