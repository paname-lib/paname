# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

import warnings
from dataclasses import InitVar, dataclass, field
from pathlib import Path
from typing import Any, List, Literal, Optional, Protocol, runtime_checkable

import numpy as np

from paname.io.dataset import DataloaderBuilder, MIADataset


SHADOW_TRAINER_PARTY = Literal["USER"]  # Only extern shadow model training for now
RESAMPLING_SHADOW = Literal["HALF"]  # Only resampling method is : Each sample in half the models (RMIA)


@dataclass
class ShadowModelPoolInfos:
    """
    Encapsulates the state of a Shadow Model Pool.
    Acts as the 'Registry' containing paths and training indices.

    #TODO is this object necessary ? Or Put it directly in the Pool ?
    # Pros : It can be easily serialized. Cons : One more object
    #TODO list of indices or mask ?
    # TODO Enforce a dataset here ? Or dataset hashing for consistency when running the inference ?
    # TODO add default json load/save
    #TODO Dataset metadata (length, name, hash, ...)
    """

    shadow_mia_dataset: InitVar[MIADataset]
    shadow_mia_dataset_hash: str = field(default="")  # Need the hash of the dataset it was trained on by default
    shadow_mia_dataset_size: int | None = field(default=None)
    # TODO maybe tolerate to not set hash but would be bad practice / risky
    model_paths: List[str] = field(default_factory=list)
    membership_indices: List[np.ndarray] = field(default_factory=list)
    resampling_shadow = "HALF"
    trained_by: SHADOW_TRAINER_PARTY = "USER"

    def __post_init__(self, shadow_mia_dataset: Optional[MIADataset]):
        """Validation to ensure data consistency."""

        # Save huggingface's dataset fingerprint
        if shadow_mia_dataset is not None:  # TODO ensure we have it always ?
            self.shadow_mia_dataset_hash = shadow_mia_dataset.fingerprint
            self.shadow_mia_dataset_size = len(shadow_mia_dataset.huggingface_dataset)

        # Ensure same number of models & indices list
        if len(self.model_paths) != len(self.membership_indices):
            raise ValueError(
                f"Registry Mismatch: {len(self.model_paths)} paths vs " f"{len(self.membership_indices)} index sets."
            )

    def validate_resampling(self) -> None:  # TODO n_samples not needed if dataset metadata saved
        """Warns if resampling doesn't follow the expected HALF resampling pattern (each sample in ~n/2 models)."""

        if not self.membership_indices:
            return

        n_models = len(self.model_paths)
        membership_counts = np.zeros(self.shadow_mia_dataset_size, dtype=int)
        for indices in self.membership_indices:
            membership_counts[indices] += 1

        expected = n_models // 2
        mean_count = membership_counts.mean()
        if not np.isclose(mean_count, expected, atol=1):
            warnings.warn(
                f"Unbalanced resampling in shadow model pool: samples appear in {mean_count:.1f} models on average, "
                f"expected ~{expected} for HALF resampling with {n_models} models.",
                UserWarning,
                stacklevel=2,
            )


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

    # TODO should population dataset be wrapped (MIADataset) or not necessarily ? Depends on the threat model ?
    # - If user trained : just need the indices
    # - If auditor trained : just need the indices
    # - If native paname trained : need MIADataset/uniformization ?

    def __init__(self, shadow_model_pool_infos: ShadowModelPoolInfos, wrapper_class, model_serializer: ModelSerializer):
        # TODO LATER : native fit when user trainig loop is provided ?
        self.shadow_model_pool_infos = shadow_model_pool_infos
        self.wrapper_class = wrapper_class
        self.model_serializer = model_serializer

    # TODO cheks on pop dataset
    # - check of resampling ?
    # - check on size, OOD or not ... (default methods for that ?)

    def _assert_is_shadow_training_dataset(self, dataset: MIADataset) -> None:
        expected_hash = self.shadow_model_pool_infos.shadow_mia_dataset_hash
        if expected_hash and dataset.fingerprint != expected_hash:
            raise ValueError(
                f"Dataset fingerprint mismatch between ShadowPool {expected_hash} and Input {dataset.fingerprint}"
            )

    def _load_model(self, i):
        raw_model = self.model_serializer.load(self.shadow_model_pool_infos.model_paths[i])
        wrapped_model = self.wrapper_class(raw_model)  # TODO should be parametrizable
        return wrapped_model

    def query_shadow_models_signal_on_dataset(
        self, dataset: MIADataset, dataloader_factory: DataloaderBuilder, signal_extractor_fn
    ) -> np.ndarray:
        """
        Note : On dataset/dataloader rather than batch because loading model can be time consuming.

        # TODO where wrapper ? What happens with pre-computed wrappers ?
        # TODO checking name/hash of dataloader/dataset is it useful ?
        # TODO LATER cache signals when big ?

        Returns :
            np.ndarray of shape (dataset length, signal_dimension)
        """

        dataloader = dataloader_factory(dataset)

        shadow_signals = []
        for i, _ in enumerate(self.shadow_model_pool_infos.model_paths):

            # Load mdoel
            wrapped_model = self._load_model(i)

            # compute mia score for each batch separately
            batch_scores = [signal_extractor_fn(wrapped_model, batch) for batch in dataloader]

            # Concatenate batches
            shadow_signals.append(np.concatenate(batch_scores))

        return np.stack(shadow_signals)
