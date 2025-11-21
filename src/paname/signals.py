from typing import Any, List

import numpy as np



class ModelAttackSignal:
    def __call__(self, model, dataloader) -> List[Any]:
        """ To factorize getting signals from models and dataloader """
        raise NotImplementedError


class ModelLoss(ModelAttackSignal):
    def __call__(self, model, dataloader) -> List[Any]:
        """Aggregated loss. Could be also per token for Sequence models like LLMs. TODO is this an option ?"""
        
        if dataloader.dataset.y is not None:
            return [loss.item() for x, y in dataloader for loss in model.get_loss(x, y)]
        else:
            return [loss.item() for x in dataloader for loss in model.get_loss(x, None)]
        

class ModelLossPerToken(ModelAttackSignal):
    def __call__(self, model, dataloader) -> List[Any]:
        """Loss per token. Could be also aggregated for Sequence models like LLMs. TODO is this an option ?"""
        
        if dataloader.dataset.y is not None:
            return [loss.item() for x, y in dataloader for loss in model.get_loss_per_token(x, y)]
        else:
            return [loss.item() for x in dataloader for loss in model.get_loss_per_token(x, None)]

"""
class ModelLossPerToken(ModelAttackSignal):

class ModelLogits(ModelAttackSignal):
    def __call__(self, model, data_iterator, expand=False) -> List[Any]:
        return [(model.get_logits(x, expand=expand)) for x in data_iterator]


class ModelProba(ModelAttackSignal):
    def __call__(self, model, data_iterator, expand=False) -> List[Any]:
        return [(model.get_proba(x, expand=expand)) for x in data_iterator]
"""