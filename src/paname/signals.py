from typing import Any, List

import numpy as np


class ModelAttackSignal:
    def __call__(self, model, dataset) -> List[Any]:
        """ data iterator acts like Leakpro's input_handler"""
        raise NotImplementedError


class ModelLoss(ModelAttackSignal):
    def __call__(self, model, dataset, expand=False) -> List[Any]:
        """Aggregated loss. Could be also per token for Sequence models like LLMs. TODO is this an option ?"""
        
        
        
        #TODO Fix for now, where to handle ??? Both cases of dataset & dataloader ? Does it make sense ?
        from paname.io.dataset import OnDiskDataset, OnMemoryDataset
        if type(dataset) == OnMemoryDataset:
            return model.get_loss(dataset.x, dataset.y).tolist()
        else:
            return [(model.get_loss(x, y, expand=expand)) for (x, y) in dataset]


"""
class ModelLogits(ModelAttackSignal):
    def __call__(self, model, data_iterator, expand=False) -> List[Any]:
        return [(model.get_logits(x, expand=expand)) for x in data_iterator]


class ModelProba(ModelAttackSignal):
    def __call__(self, model, data_iterator, expand=False) -> List[Any]:
        return [(model.get_proba(x, expand=expand)) for x in data_iterator]
"""