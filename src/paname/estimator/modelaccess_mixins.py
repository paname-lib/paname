# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

from abc import ABC, abstractmethod
from typing import Any, Optional

import numpy as np

from paname.estimator.base_estimator import WrappedTargetModel


class ClosedWeightsModelMixin(WrappedTargetModel, ABC):

    @abstractmethod
    def get_loss(self, x: Any, y: Optional[Any] = None) -> np.ndarray:
        raise NotImplementedError

    @abstractmethod
    def get_logits(self, x: Any) -> np.ndarray:
        raise NotImplementedError

    @abstractmethod
    def get_probabilities(self, x: Any) -> np.ndarray:
        raise NotImplementedError


class OpenWeightsModelMixin(ClosedWeightsModelMixin, ABC):
    @abstractmethod
    def get_activation(self, x: Any) -> Any:
        raise NotImplementedError

    @abstractmethod
    def get_gradient(self, x: Any) -> Any:
        raise NotImplementedError

    @abstractmethod
    def get_loss_gradient(self, x: Any, y: Optional[Any] = None) -> Any:
        raise NotImplementedError
