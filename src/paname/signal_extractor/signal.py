from abc import ABC, abstractmethod

from paname.signal_extractor.base import LogitsSignalExtractor, LossSignalExtractor, L
import numpy as np
from torch.utils.data import DataLoader

class Signal(ABC):
    #TODO add for batch only ? """
    
    def __init__(self, cache=False):
        self.cache = cache


class Labels(Signal):
    """Logits from a model & dataloader"""
        
    def __call__(self, model: LogitsSignalExtractor, dataloader: DataLoader):
        """ Iterate over dataloader """
        
        # compute mia score for each batch separately
        batch_logits_list = [model.get_logits(batch) for batch in dataloader]
        self._logits = np.concatenate(batch_logits_list)
        
        #TODO possible cache it ?
        if self.cache:
            raise ValueError("Caching not yet implemented. May need to hash both model & dataset")
        
        return self._logits

    def to_array(self):
        return self._logits


class Logits(Signal):
    """Logits from a model & dataloader"""
        
    def __call__(self, model: LogitsSignalExtractor, dataloader: DataLoader):
        """ Iterate over dataloader """
        
        # compute mia score for each batch separately
        batch_logits_list = [model.get_logits(batch) for batch in dataloader]
        self._logits = np.concatenate(batch_logits_list)
        
        #TODO possible cache it ?
        if self.cache:
            raise ValueError("Caching not yet implemented. May need to hash both model & dataset")
        
        return self._logits

    def to_array(self):
        return self._logits


class Loss(Signal):
    """Loss from a model & dataloader"""
        
    def __call__(self, model: LossSignalExtractor, dataloader: DataLoader):
        """ Iterate over dataloader """
        
        # compute mia score for each batch separately
        batch_logits_list = [model.get_loss(batch) for batch in dataloader]
        self._logits = np.concatenate(batch_logits_list)
        
        #TODO possible cache it ?
        if self.cache:
            raise ValueError("Caching not yet implemented. May need to hash both model & dataset")
        
        return self._logits

    def to_array(self):
        return self._logits