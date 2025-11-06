from typing import Any
import numpy as np


class ModelAttackSignal():
    def __call__(self, model, dataset) -> np.ndarray:
        raise NotImplementedError

class ModelLogit(ModelAttackSignal):
    def __call__(self, model, dataset):
        return [0.5]*len(dataset)
    
class ModelLoss(ModelAttackSignal):
    def __call__(self, model, dataset):
        return [0]*len(dataset)