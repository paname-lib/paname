# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

import warnings
from dataclasses import InitVar, dataclass, field
from pathlib import Path
from typing import Any, List, Literal, Optional, Protocol, runtime_checkable

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator
from typing_extensions import Self

from paname.io.dataset import DataloaderBuilder, MIADataset


SHADOW_TRAINER_PARTY = Literal["USER"]  # Only extern shadow model training for now
RESAMPLING_SHADOW = Literal["HALF"]  # Only resampling method is : Each sample in half the models (RMIA)


class ShadowDatasetMetadata(BaseModel):
    """Immutable metadata about the dataset used for training.
    # TODO Maybe move it to paname/io/dataset.py if more generic / used in other parts of code
    # TODO add a dataset name ?
    # TODO Hashing could be more robust leverating content
    """

    dataset_name: str
    fingerprint: str = Field(..., min_length=1, description="Dataset hash. (Default to huggingface fingerprint)")
    size: int = Field(..., gt=0, description="Dataset size")

    @classmethod
    def from_dataset(cls, dataset_name: str, dataset: MIADataset) -> Self:
        """Factory to create metadata from a live dataset."""
        return cls(dataset_name=dataset_name, fingerprint=dataset.fingerprint, size=len(dataset))


DEFAULT_DATASET_METADATA = ShadowDatasetMetadata(dataset_name="default", fingerprint="Null", size=1)


class ShadowModelPoolInfos(BaseModel):
    """
    State of a Shadow Model Pool (model paths & training indices).

    # TODO LATER list of indices or mask ?
    # TODO LATER Full Dataset and/or Dataset Hash ?
    # TODO LATER add serialization / default json load/save
    # TODO LATER Checks on model performance also ???
    """

    # Shadow Model + Indices Registry
    model_paths: List[str] = Field(default_factory=list)
    # TODO Not so consistent with paname.io.dataset MIADataset (column in dataset)
    membership_indices: List[List[int]] = Field(default_factory=list) # TODO compatibility np.ndarray / List[int]  ?
    

    # Dataset metadata (Hash, name, length ...) (and/or dataset ?)
    dataset_metadata: ShadowDatasetMetadata

    # Shadow Model Configuration
    resampling_shadow: RESAMPLING_SHADOW = "HALF"
    trained_by: SHADOW_TRAINER_PARTY = "USER"

    @classmethod
    def from_pretrained(
        cls,
        dataset_name: str,
        dataset: MIADataset,
        model_paths: List[str],
        membership_indices: List[List[int]],
    ) -> "ShadowModelPoolInfos":
        """Factory. Use @model_validator(mode='before') ?"""
        return cls(
            dataset_metadata=ShadowDatasetMetadata.from_dataset(dataset_name, dataset),
            model_paths=model_paths,
            membership_indices=membership_indices,
        )

    @model_validator(mode="after")
    def _check_registry_consistency(self) -> Self:

        # Checks on Shadow : Ensure same number of models & indices list
        if len(self.model_paths) != len(self.membership_indices):
            raise ValueError(
                f"Registry Mismatch: {len(self.model_paths)} paths vs " f"{len(self.membership_indices)} index sets."
            )
        return self

    def check_resampling_balance(self):
        """
        Warns if resampling doesn't follow the expected HALF pattern (cf RMIA).
        #TODO for now relaxed (mean), but can be enforced to be strict.
        """

        # Expecter number of models per sample
        n_models = len(self.model_paths)
        expected = n_models // 2

        # For each sample, how many occurences in model training sets ? (n_samples, count)
        membership_counts = np.zeros(self.dataset_metadata.size, dtype=int)
        for indices in self.membership_indices:
            membership_counts[indices] += 1


        # Allow one model of difference in count
        difference = np.abs(membership_counts - expected)
        at_least_1_model_difference = np.clip(np.abs(membership_counts - expected)-1, a_min=0, a_max=None)
        difference_count = np.sum(at_least_1_model_difference)

        # Warning if resampling is not respected
        if not np.isclose(difference_count, 0, atol=1):
            warnings.warn(
                f"Unbalanced resampling: samples appear in {np.mean(membership_counts):.1f} models on average, "
                f"expected ~{expected} for HALF resampling. \n "
                f"Summed error (tolerance of 1) to HALF is {difference_count}.",
                UserWarning,
                stacklevel=2,
            )
        return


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
        expected_hash = self.shadow_model_pool_infos.dataset_metadata.fingerprint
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
