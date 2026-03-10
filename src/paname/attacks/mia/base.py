# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

"""Base classes for membership inference attacks."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Generic, Literal, TypeVar

import numpy as np
from sklearn.exceptions import NotFittedError

from paname.io.dataset import DataloaderBuilder, MIADataset
from paname.signal_extraction.estimators.base import AbstractEstimator


MIAScore = np.ndarray
BatchT = TypeVar("BatchT")

ModelAccess = Literal["Label-only", "Black-Box", "White-Box"]
FitDataRequirement = Literal["none", "distribution", "labeled"]
DataModality = Literal["image", "text", "tabular", "audio", "agnostic"]


@dataclass(frozen=True)
class MIACard:
    """Structured documentation for MIAs."""

    name: str
    paper_link: str
    year: int
    description: str
    # Threat Model
    required_model_access: ModelAccess
    requires_retraining: bool  # shadow and/or reference models
    fit_data_requirement: FitDataRequirement
    data_modality: DataModality
    threat_model_description: str


class AbstractMIA(ABC, Generic[BatchT]):
    requires_fitting: bool = True  # Whether fit_mia is required before running compute_mia_score

    """MIAs score the likelihood that a data sample was member of a model's training set.

    Parameters
    ----------

    estimator : AbstractEstimator
        The target model or estimator to attack.
    """

    def __init__(self, estimator: AbstractEstimator):
        self._estimator = estimator

    @property
    def is_fitted(self) -> bool:
        return False

    @abstractmethod
    def fit_mia(self, mia_dataset: MIADataset, dataloader_builder: DataloaderBuilder[BatchT]) -> None:
        """Fit the MIA.

        Some MIAs require fitting (e.g. fitting n shadow models for RMIA,
        fitting attack model for AttackModel MIA), while others do not
        (e.g. signal-based MIA like loss or gradient norm).

        Parameters
        ----------

        mia_dataset : MIADataset
            The dataset used to fit the attack model.

        dataloader_builder : DataloaderBuilder[BatchT]
            A callable that returns an iterable dataloader over the dataset.
        """
        pass

    @abstractmethod
    def compute_batch_mia_score(self, batch: BatchT) -> MIAScore:
        """Computes mia scores for a single batch. Must return a 1D array of mia scores.
        Higher score = more likely member.

        Parameters
        ----------

        batch : BatchT
            A batch of data from the dataloader.

        Returns
        -------

        batch_scores : MIAScore
            A 1D array of mia scores.
        """
        raise NotImplementedError

    def compute_mia_score(self, mia_dataset: MIADataset, dataloader_builder: DataloaderBuilder[BatchT]) -> MIAScore:
        """Computes the continuous mia score on dataset.

        The higher the score the higher the chance to be a member.
        By default this method computes per-batch (per-sample) scores, but this behavior
        can be overridden in child classes.

        This method is typically used with direct signal-extraction based MIA
        (e.g. loss, norm of gradient).

        Override if :
        - raw data is required (e.g. neighborhood attack builds neighbor from mia_dataset, although we could
        also use "rich" batch that contain both raw and processed data).

        Parameters
        ----------

        mia_dataset : MIADataset
            The dataset to score.

        dataloader_builder : DataloaderBuilder[BatchT]
            A callable that returns an iterable dataloader over the dataset.

        Returns
        -------

        batch_scores : np.ndarray
            A 1D array of mia scores containing the concatenated results of all batches.
            Shape: `(n_samples,)`.

        Notes
        -----
        **On threat model & current mia interface:**
        Note that dataloader_builder includes both target model preprocessing & collate logics.
        We provide these for now, in order to give as much freedom as possible to build attacks.
        However, knowing true preprocessing & collate logics is part of the threat model.
        Be watchful of data leakage in the cases it is not assumed that the attacker has these information.

        On output determinism :
        Note that implementation of the wrapper must ensure deterministic behavior (e.g., disabling dropout/batch-norm).

        On exceeding memory with signals (e.g. with LLM logits):
            - Save on disk with Memory Mapping ?
            - Use fromiter :
                batch_scores_generator = (self.compute_batch_mia_score(batch) for batch in dataloader)
                flat_generator = itertools.chain.from_iterable(batch_scores_generator)
                mia_scores = np.fromiter(flat_generator, dtype=np.float32, count=total_count)
        """

        # Attack must be already fitted if it requires fitting
        if self.requires_fitting and not self.is_fitted:
            raise NotFittedError(f"{self.__class__.__name__} must be fitted first.")

        # User provided dataloader builder for arrow table dataset
        dataloader = dataloader_builder(mia_dataset)

        # compute mia score for each batch separately
        batch_scores = [self.compute_batch_mia_score(batch) for batch in dataloader]

        # Concatenate batches
        return np.concatenate(batch_scores)

    def _raise_if_estimator_type_is_not(self, estimator, estimator_type):
        if not isinstance(estimator, estimator_type):
            raise TypeError(
                f"{type(self).__name__} requires an estimator that implements {estimator_type.__name__} "
                "specific method."
            )
