# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

import warnings
from abc import ABC, abstractmethod
from typing import List, Literal

import numpy as np
from pydantic import BaseModel, Field
from typing_extensions import Self

from paname.io.dataset import DataloaderBuilder, MIADataset


# TODO does it extends to API / Pre computed-signals ?

SHADOW_TRAINER_PARTY = Literal["USER"]  # Only extern shadow model training for now
RESAMPLING_SHADOW = Literal["HALF"]  # Only resampling method is : Each sample in half the models (RMIA)

Signal = np.ndarray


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


class ShadowModelPoolInfos(BaseModel):
    """
    State of a Shadow Model Pool.

    # TODO LATER list of indices or mask ?
    # TODO LATER Full Dataset and/or Dataset Hash ?
    # TODO LATER add serialization / default json load/save
    # TODO LATER Checks on model performance also ???
    """

    # Dataset metadata (Hash, name, length ...)
    dataset_metadata: ShadowDatasetMetadata

    # Shadow Model Configuration
    resampling_shadow: RESAMPLING_SHADOW = "HALF"
    trained_by: SHADOW_TRAINER_PARTY = "USER"

    # Indices that were used for shadow model training
    membership_indices: List[List[int]] = Field(default_factory=list)
    # TODO Not so consistent with paname.io.dataset MIADataset (column in dataset)
    # TODO compatibility np.ndarray / List[int]  ?

    @property
    def n_shadow(self) -> int:
        return len(self.membership_indices)

    def check_resampling_balance(self):
        """
        Warns if resampling doesn't follow the expected HALF pattern (cf RMIA).
        #TODO for now relaxed (mean), but can be enforced to be strict.
        """

        # Expecter number of models per sample
        expected = self.n_shadow // 2

        # For each sample, how many occurences in model training sets ? (n_samples, count)
        membership_counts = np.zeros(self.dataset_metadata.size, dtype=int)
        for indices in self.membership_indices:
            membership_counts[indices] += 1

        # Allow one model of difference in count
        difference = np.abs(membership_counts - expected)
        at_least_1_model_difference = np.clip(difference - 1, a_min=0, a_max=None)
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


class AbstractShadowModelPool(ABC):

    # TODO does it extends to API / Pre computed-signals ?
    # TODO LATER : native fit when user trainig loop is provided ?
    # TODO should population dataset be wrapped (MIADataset) or not necessarily ? Depends on the threat model ?
    # - If user trained : just need the indices
    # - If auditor trained : just need the indices
    # - If native paname trained : need MIADataset/uniformization ?
    # TODO Add a chek on pop dataset ?
    # - check on size, OOD or not ... (default methods for that ?)

    def __init__(self, shadow_model_pool_infos: ShadowModelPoolInfos):
        self.shadow_model_pool_infos = shadow_model_pool_infos

        # Checks for resampling properties in Shadow Model Pool Infos
        self.shadow_model_pool_infos.check_resampling_balance()

    @property
    def n_shadow(self) -> int:
        return self.shadow_model_pool_infos.n_shadow

    def assert_is_shadow_training_dataset(self, dataset: MIADataset) -> None:
        """For MIA, in case of shadow models trained by the user, to assess dataset consistency."""
        expected_hash = self.shadow_model_pool_infos.dataset_metadata.fingerprint
        if expected_hash and dataset.fingerprint != expected_hash:
            raise ValueError(
                f"Dataset fingerprint mismatch between ShadowPool {expected_hash} and Input {dataset.fingerprint}"
            )

    @abstractmethod
    def query_shadow_models_signal_on_dataset(
        self, dataset: MIADataset, dataloader_factory: DataloaderBuilder, signal_extractor_fn
    ) -> np.ndarray:
        """
        # TODO pre-computed signals ? (Specific subclass ?)
        # TODO LATER cache signals when big ?
        # TODO Parallel ?
        """

        raise NotImplementedError
