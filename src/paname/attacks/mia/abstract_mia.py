# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

from abc import ABC, abstractmethod
from typing import Any, Generic, TypeVar

import numpy as np

from paname.io.dataset import DataloaderBuilder, MIADataset


MIAScore = np.ndarray
BatchT = TypeVar("BatchT")
# SignalT = TypeVar("SignalT") #TODO use intermediate callable Signal object ? (GradientNorm, Loss, Logits ...)


class AbstractMIA(ABC, Generic[BatchT]):
    """MIAs score the likelihood that a data sample was member of a model's training set."""

    requires_fitting: bool = False
    supports_fit_predict: bool = False
    supports_online: bool = False


    def __init__(self, estimator: Any):  # TODO Should we replace Any with e.g. BaseEstimator ?
        self._estimator = estimator
        self.is_fitted = not self.requires_fitting

        # TODO add MIA card (threat model, paper link ...)
        # TODO HPO

    def fit_mia(self, mia_dataset: MIADataset, dataloader_builder: DataloaderBuilder[BatchT]) -> None:
        """Fit the MIA. No-op by default. Override for attacks that need calibration.

        Included in fit_mia :
        - Validates configuration + shadow pool compatibility (if relevant).
        - Computes/stores calibration state as attribute if needed.
        - Second call is a no-op.

        Examples of attacks that do not override:
            - LossMIA : computes loss directly and returns it as MIAScore

        Examples of attacks that override:
            - RMIA: calibrates and save ratio_z on population data
            - ShadowAttackModelMIA: trains the attack classifier on shadow signals and save it as attribute
        """
        self.is_fitted = True

    @abstractmethod
    def compute_batch_mia_score(self, batch: BatchT) -> MIAScore:
        """Computes mia scores for a single batch. Must return a 1D array of mia scores.
        Higher score = more likely member."""
        raise NotImplementedError

    def compute_mia_score(self, mia_dataset: MIADataset, dataloader_builder: DataloaderBuilder[BatchT]) -> MIAScore:
        """Computes the continuous mia score on dataset.
        Higher score = more likely member.
        Requires fitted state.

        Default behaviour is to compute per-batch scores. Override for attacks that need
        - full dataset access instead of per-batch access at inference.
        - raw data access before preprocessing (e.g. neighbor attack).

        NOTE: On threat model & current mia interface :
        dataloader_builder includes both target model preprocessing & collate logics. We provide these for
        now, in order to give as much freedom as possible to build attacks. However, knowing true preprocessing &
        collate logics is part of the threat model. Be watchful of data leakage in the cases it is not assumed that
        the attacker has these information.

        NOTE: SignalExtractor determinism:
        Note that implementation of the wrapper must ensure deterministic behavior (e.g., disabling dropout/batch-norm).

        NOTE: Dataloader determinism:
        Given our implementation (no data hash/indexing), we rely on the dataloader to be deterministic.

        NOTE: OOM errors:
        It is likely we may OOM on LLM logits, with big enough datasets. This issue can also be addressed via an
        intermediate signal abstraction layer. Possible workaround include:
            - Save on disk ?
            - Use fromiter ?
        """
        self._raise_if_not_fitted()

        # User provided dataloader builder for arrow table dataset
        dataloader = dataloader_builder(mia_dataset)

        # compute mia score for each batch separately
        batch_scores = [self.compute_batch_mia_score(batch) for batch in dataloader]

        # Concatenate batches
        return np.concatenate(batch_scores)
    
    def _raise_if_estimator_type_is_not(self, estimator, estimator_type):
        if not isinstance(estimator, estimator_type):
            raise TypeError(
                f"{type(self).__name__} requires an estimator that implements {estimator_type} specific method."
            )

    def _raise_if_not_fitted(self) -> None:
        if self.requires_fitting and not self.is_fitted:
            raise ValueError(
                f"{type(self).__name__} requires fit_mia() before compute_mia_score()."
            )