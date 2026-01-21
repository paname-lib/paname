import numpy as np
from pydantic import Field
from typing import Any
from paname.io.dataset import DataloaderBuilder, MIADataset

# Import your base classes
from .shadow_model_pool import AbstractShadowModelPool, ShadowModelPoolInfos

class PrecomputedShadowModelPoolInfos(ShadowModelPoolInfos):
    """
    State for Precomputed Signals (No model paths, just one signal file).
    """
    signals_file_path: str = Field(..., description="Path to .npy file")

class PrecomputedShadowModelPool(AbstractShadowModelPool):
    
    def __init__(self, shadow_model_pool_infos: PrecomputedShadowModelPoolInfos):
        super().__init__(shadow_model_pool_infos)
        # Typed reference for internal use
        self.precomputed_infos = shadow_model_pool_infos

    def query_shadow_models_signal_on_dataset(
        self, 
        dataset: MIADataset, 
        dataloader_factory: DataloaderBuilder, # Received but ignored
        signal_extractor_fn: Any               # Received but ignored
    ) -> np.ndarray:
        

        # 2. Load
        print(f"Loading signals from {self.precomputed_infos.signals_file_path}")
        signals = np.load(self.precomputed_infos.signals_file_path)

        # 3. Shape Safety Check
        if signals.shape[0] != self.n_shadow:
             raise ValueError(f"Mismatch: File has {signals.shape[0]} models, Infos has {self.n_shadow}")

        return signals