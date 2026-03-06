# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Generic, Literal, TypeVar

import numpy as np
from sklearn.exceptions import NotFittedError

from paname.io.dataset import DataloaderBuilder, MIADataset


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
    """MIAs score the likelihood that a data sample was member of a model's training set."""

    requires_fitting: bool = True  # Whether fit_mia is required before running compute_mia_score
    attack_card: MIACard
    # NOTE: also requires_shadow_models ? supports_fit_predict ?

    def __init__(self, estimator: Any):  # TODO Should we replace Any with e.g. BaseEstimator ?
        self._estimator = estimator

        # TODO add MIA card (threat model, paper link ...)
        # TODO HPO

    @property
    def is_fitted(self) -> bool:
        return False

    @abstractmethod
    def fit_mia(self, mia_dataset: MIADataset, dataloader_builder: DataloaderBuilder[BatchT]) -> None:
        """Fit the MIA. Override for attacks that need calibration.
        Attacks that do not require fit should implement an explicit no-op fit.

        Included in fit_mia :
        - Validates configuration + shadow pool compatibility (if relevant).
        - Computes/stores calibration state as attribute if needed.
        - after fit_mia, check_is_fitted() should return True

        Examples:
            - LossMIA : computes loss directly and returns it as MIAScore
            - ShadowAttackModelMIA:
                - validate ShadowModelPool, save as trained attribute
                - trains the attack classifier on shadow signals, save it as trained attribute
            - LiRA:
                - validate ShadowModelPool, save as trained attribute
            - RMIA (to add):
                - validate ShadowModelPool, save as trained attribute
                - compute and save ratio_z (population data)


        TODO: Could we / Do we want to derive from sklearn.base ? (thus really have a fit/predict/fit_predict interface)

        NOTE: for scikit-learn is_fitted convention see :
        - https://scikit-learn.org/stable/modules/generated/sklearn.utils.validation.check_is_fitted.html
        - https://scikit-learn.org/stable/auto_examples/developing_estimators/sklearn_is_fitted.html

        """
        pass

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
