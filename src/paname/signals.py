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
        """Aggregated loss. Could be also per token for Sequence models like LLMs. TODO is this an option ?"""

        if dataloader.dataset.y is not None:
            return [loss.item() for x, y in dataloader for loss in model.get_loss(x, y)]
        else:
            return [loss.item() for x in dataloader for loss in model.get_loss(x, None)]
