# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

from dataclasses import InitVar, dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal, Protocol, runtime_checkable

import numpy as np

from paname.io.dataset import DataloaderBuilder, MIADataset


SHADOW_TRAINER_PARTY = Literal["USER", "AUDITOR", "DEFAULT_PANAME"]
RESAMPLING_SHADOW = Literal["HALF"]  # Each sample in half the models


@dataclass
class ShadowModelPoolInfos:
    """
    Encapsulates the state of a Shadow Model Pool.
    Acts as the 'Registry' containing paths and training indices.

    #TODO is this object necessary ? Or Put it directly in the Pool ?
    # Pros : It can be easily serialized. Cons : One more object
    #TODO list of indices or mask ?
    """

    shadow_mia_dataset: InitVar[MIADataset | None] = None
    shadow_mia_dataset_hash: str = field(default="")  # Hash of the dataset it was trained on
    model_paths: list[str] = field(default_factory=list)
    membership_indices: list[np.ndarray] = field(default_factory=list)
    cached_signals: np.ndarray | None = field(default=None, repr=False)  # Shape: (n_models, n_samples, signal_dim)
    resampling_shadow: RESAMPLING_SHADOW = "HALF"
    trained_by: SHADOW_TRAINER_PARTY = "USER"

    def __post_init__(self, shadow_mia_dataset: MIADataset | None):
        """Validation to ensure data consistency."""
        if shadow_mia_dataset is not None:
            self.shadow_mia_dataset_hash = shadow_mia_dataset.fingerprint

        if len(self.model_paths) != len(self.membership_indices):
            raise ValueError(
                f"Registry Mismatch: {len(self.model_paths)} paths vs {len(self.membership_indices)} index sets."
            )

    def add_model(self, path: str | Path, indices: np.ndarray) -> None:
        """Helper to register a new model."""
        self.model_paths.append(str(path))  # Normalize to str for serialization
        self.membership_indices.append(indices)


@runtime_checkable
class ModelSerializer(Protocol):
    """
    The interface that any backend handler must satisfy.
    """

    extension: str
    is_directory: bool

    def save(self, model: Any, path: Path) -> None:
        """Saves the model to the specific path."""
        ...

    def load(self, path: Path) -> Any:
        """Loads and returns the model from the path."""


class ShadowModelPool:
    """
    Manages a pool of shadow models for MIA attacks.

    Handles model loading, signal extraction, and caching. The population dataset
    is not stored (can be heavy); instead, signals are cached after first computation.
    
    # TODO should population dataset be wrapped (MIADataset) or not necessarily ? Depends on the threat model ?
    # - If user trained : just need the indices
    # - If auditor trained : just need the indices
    # - If native paname trained : need MIADataset/uniformization ?
    """

    def __init__(
        self,
        shadow_model_pool_infos: ShadowModelPoolInfos,
        wrapper_class: type,
        model_serializer: ModelSerializer,
    ):
        # TODO LATER: native fit when user training loop is provided
        self.shadow_model_pool_infos = shadow_model_pool_infos
        self.wrapper_class = wrapper_class
        self.model_serializer = model_serializer

    # TODO cheks on pop dataset
    # - check of resampling ?
    # - check on size, OOD or not ... (default methods for that ?)

    def _load_model(self, i: int) -> Any:
        raw_model = self.model_serializer.load(self.shadow_model_pool_infos.model_paths[i])
        wrapped_model = self.wrapper_class(raw_model)
        return wrapped_model

    def _validate_dataset(self, dataset: MIADataset) -> None:
        """Validates that the dataset matches the one used for shadow model training."""
        expected_hash = self.shadow_model_pool_infos.shadow_mia_dataset_hash
        if expected_hash and dataset.fingerprint != expected_hash:
            raise ValueError(
                f"Dataset fingerprint mismatch. Expected {expected_hash}, got {dataset.fingerprint}. "
                "Ensure you're using the same dataset used during shadow model training."
            )

    def get_or_compute_signals(
        self,
        dataset: MIADataset,
        dataloader_builder: DataloaderBuilder,
        signal_fn: Callable[[Any, Any], np.ndarray],
        force_recompute: bool = False,
    ) -> np.ndarray:
        """
        Returns cached signals or computes them if not available.

        Returns:
            np.ndarray of shape (n_models, n_samples, signal_dim)
        """
        self._validate_dataset(dataset)

        if not force_recompute and self.shadow_model_pool_infos.cached_signals is not None:
            return self.shadow_model_pool_infos.cached_signals

        signals = self._compute_signals(dataset, dataloader_builder, signal_fn)
        self.shadow_model_pool_infos.cached_signals = signals
        return signals

    def _compute_signals(
        self,
        dataset: MIADataset,
        dataloader_builder: DataloaderBuilder,
        signal_fn: Callable[[Any, Any], np.ndarray],
    ) -> np.ndarray:
        """Computes signals for all shadow models on the dataset."""
        dataloader = dataloader_builder(dataset)

        shadow_signals = []
        for i in range(len(self.shadow_model_pool_infos.model_paths)):
            # Load model
            wrapped_model = self._load_model(i)

            # Compute signal for each batch
            batch_signals = [signal_fn(wrapped_model, batch) for batch in dataloader]

            # Concatenate batches
            shadow_signals.append(np.concatenate(batch_signals))

        return np.stack(shadow_signals)

    def query_shadow_models_signal_on_dataset(
        self,
        dataset: MIADataset,
        dataloader_factory: DataloaderBuilder,
        signal_extractor_fn: Callable[[Any, Any], np.ndarray],
    ) -> np.ndarray:
        """
        Compute signals for all shadow models on the dataset.

        Note: Prefer using `get_or_compute_signals` for caching support.

        Returns:
            np.ndarray of shape (n_models, n_samples, signal_dim)
        """
        return self.get_or_compute_signals(dataset, dataloader_factory, signal_extractor_fn)
