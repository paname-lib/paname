from abc import ABC
from typing import Any


class WrappedTargetModel(ABC):

    def __init__(self, model: Any):
        self.model = model
        self.shadow_trainer = None
