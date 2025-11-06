from abc import ABC, abstractmethod
from typing import Any, Optional

import numpy as np


class ClosedWeightsModelMixin(ABC):

    @abstractmethod
    def get_loss(self, X: Any, y: Optional[Any] = None) -> float:
        raise NotImplementedError

    @abstractmethod
    def get_logits(self, X: Any) -> np.ndarray:
        raise NotImplementedError

    @abstractmethod
    def get_proba(self, X: Any) -> np.ndarray:
        raise NotImplementedError


class OpenWeightsModelMixin(ClosedWeightsModelMixin, ABC):
    @abstractmethod
    def get_activation(self, X: Any) -> Any:
        raise NotImplementedError

    @abstractmethod
    def get_gradient(self, X: Any) -> Any:
        raise NotImplementedError

    @abstractmethod
    def get_loss_gradient(self, X: Any, y: Optional[Any] = None) -> Any:
        raise NotImplementedError

    @abstractmethod
    def get_hessian(self, X: Any) -> Any:
        raise NotImplementedError
