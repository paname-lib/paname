from dataclasses import dataclass, field
from typing import Optional, Callable, Any
from pathlib import Path
import numpy as np
from paname.signal_extraction.estimators.base import AbstractEstimator
from paname.io.dataset import MIADataset

_SENTINEL = object() # distinguish "not passed" from None for train_shadow



@dataclass
class ZooEntryCard:
    """Metadata for a paname use-case zoo entry."""
    name: str
    modality: str # "tabular" | "image" | "text" ...
    task: str # "classification" | "regression" | "generation" ...
    framework: str # "sklearn" | "pytorch" | "huggingface" ...
    description: str = ""
    expected_metrics: dict = field(default_factory=dict) # e.g. {"loss_mia_auc": 0.72, "lira_tpr@1%fpr": 0.08}


@dataclass
class ZooEntry:
    """
    A complete auditing scenario: target model + wrapper + data + ground truth.

    Provides everything requires by Paname to run inference extraction techniques.
    """
    card: ZooEntryCard

    # Required
    _load_target_model: Callable[[], Any] # -> TargetModel
    _load_wrapper: Callable[[Any], AbstractEstimator] # TargetModel -> WrappedTargetModel (use native or define specific)
    _load_target_model_dataset: Callable[[], MIADataset] # -> MIADataset (train = IN, test = OUT)
    
    # Optional
    _load_population_dataset: Optional[Callable[[], MIADataset]] # -> MIADataset (OUT samples, IID)
    _train_shadow: Optional[Callable] = None # train_shadow if applicable, takes MIADataset as input ?