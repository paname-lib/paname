from typing import Any, List

import numpy as np
from torch.utils.data import DataLoader

from paname.estimator.base_estimator import WrappedTargetModel


class ModelAttackSignal:
    def __call__(self, model: WrappedTargetModel, dataloader: DataLoader) -> List[Any]:
        """To factorize getting signals from models and dataloader"""
        raise NotImplementedError


class ModelLoss(ModelAttackSignal):
    def __call__(self, model: WrappedTargetModel, dataloader: DataLoader) -> List[Any]:
        """Full sample loss."""
        return [loss.item() for x, y in dataloader for loss in model.get_loss(x, y)]


# TODO should we get a loss with stride for LLM ? https://huggingface.co/docs/transformers/perplexity
