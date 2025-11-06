from typing import Any, List

import numpy as np


class ModelAttackSignal:
    def __call__(self, model, data_iterator) -> List[Any]:
        raise NotImplementedError


class ModelLoss(ModelAttackSignal):
    def __call__(self, model, data_iterator, expand=False) -> List[Any]:
        """Aggregated loss. Could be also per token for Sequence models like LLMs. TODO is this an option ?"""
        return [(model.get_loss(x, expand=expand)) for x in data_iterator]


class ModelLogits(ModelAttackSignal):
    def __call__(self, model, data_iterator, expand=False) -> List[Any]:
        """TODO should it be only on ground truth class ?"""
        return [(model.get_logits(x, expand=expand)) for x in data_iterator]


class ModelProba(ModelAttackSignal):
    def __call__(self, model, data_iterator, expand=False) -> List[Any]:
        """TODO should it be only on ground truth class ?"""
        return [(model.get_proba(x, expand=expand)) for x in data_iterator]
