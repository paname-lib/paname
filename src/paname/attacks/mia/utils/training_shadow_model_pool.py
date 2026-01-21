from typing import Any, Callable, List, Protocol
import numpy as np
from pydantic import Field
from paname.io.dataset import DataloaderBuilder, MIADataset
from .shadow_model_pool import AbstractShadowModelPool, ShadowModelPoolInfos, ShadowDatasetMetadata

# --- Protocols to enforce signature of user functions ---

class ModelFactory(Protocol):
    def __call__(self) -> Any: ...

class TrainFunction(Protocol):
    """
    User-defined function to train a model.
    Args:
        model: The model instance created by factory
        dataset_indices: List of int indices to train on (subset of population)
        population_dataset: The full source dataset
    """
    def __call__(self, model: Any, subset_indices: List[int], population_dataset: MIADataset) -> None: ...


# --- Configuration ---

class InternalTrainingShadowModelPoolInfos(ShadowModelPoolInfos):
    """
    Configuration for Internal Training.
    The 'membership_indices' define the 'Recipe' (which samples go to which model).
    """
    # No extra fields needed, just the indices and metadata are enough
    pass


# --- The Pool ---

class InternalTrainingShadowModelPool(AbstractShadowModelPool):
    """
    A Pool that manages the lifecycle of Shadow Models internally.
    Pattern: Train -> Infer -> Discard.
    
    Great for:
    1. Large models that don't fit in RAM all at once.
    2. Audits where you don't want to manage file I/O.
    """

    def __init__(
        self,
        shadow_model_pool_infos: InternalTrainingShadowModelPoolInfos,
        population_dataset: MIADataset, # Source of truth for training data
        model_factory: ModelFactory,
        train_fn: TrainFunction,
        wrapper_class: Any,
    ):
        super().__init__(shadow_model_pool_infos)
        self.internal_infos = shadow_model_pool_infos
        
        # We hold the data and recipe, not the models
        self.population_dataset = population_dataset
        self.model_factory = model_factory
        self.train_fn = train_fn
        self.wrapper_class = wrapper_class
        
        # Validation
        self.assert_is_shadow_training_dataset(population_dataset)

    def query_shadow_models_signal_on_dataset(
        self, 
        dataset: MIADataset, 
        dataloader_factory: DataloaderBuilder, 
        signal_extractor_fn: Any
    ) -> np.ndarray:
        
        # We are about to run inference on 'dataset'
        # But first we must TRAIN the models on 'self.population_dataset'
        
        dataloader = dataloader_factory(dataset)
        shadow_signals = []

        print(f"Starting Internal Training & Inference for {self.n_shadow} models...")

        for i, indices in enumerate(self.internal_infos.membership_indices):
            # 1. Instantiate (Fresh model)
            model = self.model_factory()
            
            # 2. Train (User provided loop)
            # We pass indices so user logic can slice the population dataset
            self.train_fn(model, indices, self.population_dataset)
            
            # 3. Wrap
            wrapped_model = self.wrapper_class(model)
            
            # 4. Infer (Get signals on the audit dataset)
            batch_scores = [signal_extractor_fn(wrapped_model, batch) for batch in dataloader]
            shadow_signals.append(np.concatenate(batch_scores))
            
            # 5. Discard
            # Python's GC will likely reclaim 'model' here since we don't store it
            del model 
            del wrapped_model

        return np.stack(shadow_signals)