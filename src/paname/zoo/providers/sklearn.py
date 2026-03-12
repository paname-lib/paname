
from paname.signal_extraction.estimators.base import AbstractEstimator
from paname.signal_extraction.estimators.sklearn import ScikitClassifier
from paname.zoo.base import ZooEntry, ZooEntryCard
from paname.io.dataset import MIADataset

from sklearn.base import BaseEstimator

import numpy as np
import pickle
from typing import Callable, Any, Sequence
from pathlib import Path
from datasets import Dataset as ArrowDataset



def zoo_entry_from_sklearn(
        name: str,
        # training loop that yield the model
        train_fn: Callable[[MIADataset], BaseEstimator], # retrain from scratch for sklearn
        # Dataset
        _load_target_model_dataset: Callable[[], MIADataset], # _target_model_train_test_split: np.ndarray | None, 
        _load_population_dataset: Callable[[], MIADataset],
        # target model & wrapper
        _load_wrapper: Callable[[Any], AbstractEstimator],
        **card_kwargs,
    ) -> ZooEntry:
    """Build a ZooEntry from sklearn components.
    
    !!! No apriori train-tets split in these datasets
    """
    
    zoo_entry_card = ZooEntryCard(name=name, **card_kwargs)

    def _train_shadow():
        """Train a shadow model (optional)."""
        if train_fn is None:
            raise ValueError("No train_fn specified for shadow model.")
        return train_fn()

    return ZooEntry(
         card = zoo_entry_card,
         # Model & Wrapper
        _load_target_model = _load_target_model,
        _load_wrapper = _load_wrapper,
        _train_shadow = _train_shadow,
        # Datasets
        _load_target_model_dataset = _load_target_model_dataset,
        _load_population_dataset = _load_population_dataset,
    )