# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

import logging
from abc import ABC, abstractmethod
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal, TypeVar

import numpy as np
from pydantic import BaseModel, field_validator, model_validator
from typing_extensions import Self

from paname.io.dataset import DataloaderBuilder, MIADataset, raise_if_non_deterministic_dataloader
from paname.signal_extractor.signal import SignalExtractor


logger = logging.getLogger(name="paname")

# For a sample, allowed difference in how many models have seen this sample at training between :
# - expected count from ResamplingShadow method
# - empirical count from provided masks
RESAMPLING_TOLERANCE = 1

ResamplingShadow = Literal["HALF"]  # Only resampling method is : Each sample in half the models (RMIA)
BatchT = TypeVar("BatchT")
Signal = np.ndarray


class ResamplingDetails(BaseModel):
    """
    Resampling state for shadow model training.

    # TODO LATER More defensive/relevant checks ? (model performance, training loss trajectory ...)
    """

    # Membership masks for shadow model training. Shape: (n_shadow, n_samples)
    # membership_masks[i][j] = True if sample j was in shadow model i's training set
    membership_masks: list[list[bool]]

    # Shadow Model Configuration
    resampling_shadow: ResamplingShadow = "HALF"

    @field_validator("membership_masks")
    @classmethod
    def _check_masks_size_consistency(cls, masks: list[list[bool]]) -> list[list[bool]]:
        """Ensure
        - There are masks
        - All masks have the same length
        """

        # Ensure there are membership masks
        if not masks:
            raise ValueError("No membership masks provided. Cannot instantiate ResamplingDetails.")

        # Ensure membership mask sizes are consistent
        expected_size = len(masks[0])
        for i, mask in enumerate(masks):
            if len(mask) != expected_size:
                raise ValueError(
                    f"Mask {i} has {len(mask)} elements, " f"expected same size ({expected_size}) as first mask. "
                )

        return masks

    @model_validator(mode="after")
    def _check_resampling_balance(self) -> Self:
        """
        Ensure
        - Resampling follow the HALF pattern (cf RMIA paper)
        #TODO extend to other resampling patterns
        """

        # Only HALF resampling is handled for now
        if not self.resampling_shadow == "HALF":
            raise ValueError(f"Only resampling strategy handled for now is HALF. Got {self.resampling_shadow}.")

        # Expected number of models per sample
        expected = self.n_shadow // 2

        # Count how many models each sample appears in (sum over shadow models axis)
        masks_array = self.membership_masks_array
        membership_counts = masks_array.sum(axis=0)

        # Compute deviations to expected count
        difference = np.abs(membership_counts - expected)
        # Compute how many samples deviate by more than TOL
        offending_samples = difference > RESAMPLING_TOLERANCE
        offending_samples_count = np.sum(offending_samples)

        # Log per-model training set size variance (each model may get a different number of samples)
        samples_per_model = masks_array.sum(axis=1)
        logger.info(
            "Shadow model training set sizes: mean=%.1f, std=%.1f, min=%d, max=%d",
            np.mean(samples_per_model),
            np.std(samples_per_model),
            np.min(samples_per_model),
            np.max(samples_per_model),
        )

        # Raise if resampling is not respected
        if offending_samples_count > 0:
            raise ValueError(
                f"Unbalanced resampling: samples appear in {np.mean(membership_counts):.1f} models on average, "
                f"expected ~{expected} for HALF resampling (tolerance of {RESAMPLING_TOLERANCE}). \n "
                f"Got {offending_samples_count} samples which deviate beyond tolerance."
            )

        return self

    @property
    def n_shadow(self) -> int:
        return len(self.membership_masks)

    @property
    def population_dataset_size(self) -> int:
        return len(self.membership_masks[0])

    @property
    def membership_masks_array(self) -> np.ndarray:
        """Membership conversion from List[List[bool]] to np.ndarray."""
        return np.array(self.membership_masks, dtype=bool)


@dataclass
class AbstractShadowModelPool(ABC):

    # TODO Add a chek on pop dataset ? compute statistics ?
    # - check on size, OOD or not ... (default methods for that ?)

    resampling_details: ResamplingDetails

    @property
    def n_shadow(self) -> int:
        return self.resampling_details.n_shadow

    @property
    def population_dataset_size(self) -> int:
        return self.resampling_details.population_dataset_size

    def assert_same_training_dataset_size(self, dataset: MIADataset):
        """Assert same size.
        May be used as a proxy toward dataset consistency (would refute the hypothesis that it is the same dataset).
        #TODO Could there be other defensive checks ? (e.g. signal distribution shift ?)
        """
        # Check size
        if len(dataset) != self.population_dataset_size:
            raise ValueError(
                f"Dataset size mismatch: ShadowPool expects {self.population_dataset_size} samples, "
                f"got {len(dataset)}."
            )

    @abstractmethod
    def get_model_signals(self, i, dataloader: Iterable[BatchT], signal_extractor: SignalExtractor) -> Signal:
        raise NotImplementedError

    def get_signals(
        self, dataset: MIADataset, dataloader_factory: DataloaderBuilder, signal_extractor: SignalExtractor
    ) -> np.ndarray:
        """
        Compute all shadow model signals on a given dataset.

        Returns :
            np.ndarray of shape (n_shadow, dataset_length, signal_dimension)


        Note : Computation is performed on the whole dataset/dataloader rather than batch
        because loading model can be time consuming. An alternative could be to cache the model and compute on batches.

        # TODO LATER do we want to keep track of each sample idx in MIA (in dataset and/or batches ?).
        # For now we only ensure that the dataloader is deterministic to avoid misalignment between the dataset
        # and iterating over the dataloader. Will this be sufficient ?
        # TODO LATER we will probably need to cache signals when too big (e.g. llm logits) ?
        # TODO LATER will we want to parallelize inference ?
        """
        if self.n_shadow == 0:
            raise ValueError("No shadow models provided. Cannot query signals from an empty shadow model pool.")

        # Check determinism, only once
        raise_if_non_deterministic_dataloader(dataloader_factory(dataset))

        shadow_signals = []
        for i in range(self.n_shadow):

            # Dataloader (re-instanciated because could be a 1-time generator)
            dataloader = dataloader_factory(dataset)

            # compute mia score for each batch separately for shadow model i
            model_signals = self.get_model_signals(i, dataloader, signal_extractor)

            # Validate signal length matches dataset size (e.g. due to possible misalignment of the dataloader)
            expected_length = len(dataset)
            if len(model_signals) != expected_length:
                raise ValueError(
                    f"Signal length mismatch for shadow model {i}: got {len(model_signals)}, "
                    f"expected {expected_length}. "
                    "Ensure dataloader_factory returns all samples (shuffle=False, drop_last=False) "
                )

            shadow_signals.append(model_signals)

        return np.stack(shadow_signals)
