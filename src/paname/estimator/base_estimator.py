from abc import ABC, abstractmethod
from typing import Any


class WrappedTargetModel(ABC):

    def __init__(self, model: Any):
        self.model = model
        self.shadow_trainer = None

    @abstractmethod
    def get_loss(self, x: Any, y: Any | None = None) -> list[float]:
        """All models must have a get_loss method."""
        raise NotImplementedError
