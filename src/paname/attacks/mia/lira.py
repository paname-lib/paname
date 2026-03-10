# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

import logging
from dataclasses import dataclass
from typing import TypeVar

import numpy as np
from scipy.stats import norm
from sklearn.exceptions import NotFittedError

from paname.attacks.mia.abstract_onoff_shadow_mia import AbstractONOFFShadowMIA
from paname.attacks.mia.base import MIAScore
from paname.attacks.mia.shadow_models.local_model import LocalModelShadowModelPool
from paname.io.dataset import DataloaderBuilder, MIADataset
from paname.signal_extraction.estimators.base import LogitsAndTrueLabelEstimator
from paname.signal_extraction.extractors import LogitsExtractor, TrueLabelExtractor
from paname.signal_extraction.signal_formatting import estimate_gaussian_shadow_distribution, rescale_logits


logger = logging.getLogger(name="paname")

BatchT = TypeVar("BatchT")

EPSILON = 1e-30  # to avoid divisions by 0


@dataclass
class LiRAState:
    """Container for all objects created and/or validated during fit_mia."""

    shadow_model_pool: LocalModelShadowModelPool


class LiRA(AbstractONOFFShadowMIA[BatchT]):
    """
    See abstract_onoff_shadow_mia.py for details on LiRA / RMIA.

    Metadata :
    - Authors : Carlini et al.
    - Year : 2022.
    - Title : Membership Inference Attacks From First Principles
    - Acronym Attack Name : LiRA
    - Attack Name : Likelihood Ratio Attack
    - attack internal logic : statistical test (likelihood ratio, Z-test)

    Flags :
    - fit_mia : Required
    - fit_compute_mia_score : Supported (transductive for speedup)
    - Online mode : Supported (only with fit_predict for now)
    - Perturbations : Not Required
    - hyperparameter tuning : Not required (for now)

    Threat Model :
    - Computational cost : (+ user shadow model training)
        - Offline : (n_shadow + 1) inferences
        - Online : NA
    - signal : LABEL, LOGITS (=> classifiers only)
    - data : population data to calibrate on

    Miscellaneous :
        - Adapted from LeakPro
    """

    def __init__(
        self, estimator: LogitsAndTrueLabelEstimator, shadow_model_pool: LocalModelShadowModelPool, online: bool = False
    ):
        super().__init__(estimator, shadow_model_pool, online)

        # Possibly Fitted  Attributes
        self._state: LiRAState | None = None

    @property
    def state(self) -> LiRAState:
        if self._state is None:
            raise NotFittedError(
                f"Fitted state of class {LiRAState.__name__} is None." "MIA probably has not been fitted."
            )
        return self._state

    @property
    def is_fitted(self) -> bool:
        return self._state is not None

    def _acquire_signals(self, mia_dataset: MIADataset, dataloader_builder: DataloaderBuilder[BatchT]):
        logits_extractor = LogitsExtractor()
        true_labels_extractor = TrueLabelExtractor()
        labels = self._get_target_model_signals(mia_dataset, dataloader_builder, true_labels_extractor)
        target_logits = self._get_target_model_signals(mia_dataset, dataloader_builder, logits_extractor)
        shadow_logits = self.state.shadow_model_pool.get_signals(mia_dataset, dataloader_builder, logits_extractor)

        # Rescale logits
        target_rescaled_logits = rescale_logits(target_logits, labels)
        rescaled_shadow_logits = np.stack(
            [rescale_logits(shadow_logits[i], labels) for i in range(self.state.shadow_model_pool.n_shadow)]
        )

        return target_rescaled_logits, rescaled_shadow_logits

    def fit_mia(self, mia_dataset: MIADataset, dataloader_builder: DataloaderBuilder[BatchT]) -> None:
        """Validate shadow model pool against the population dataset.

        NOTE: We could save here statistics on the rescaled logits (e.g. intra/inter variance ...) that
        we could leverage to assess the ShadowModelPool relevance (distribution shift) at inference.
        Note that this is not the same as checking the consistency between ShadowModelPool training
        and fit_mia as is done in raise_if_shadow_pool_incompatible().
        """

        self.shadow_model_pool.assert_same_training_dataset_size(mia_dataset)

        if isinstance(self.shadow_model_pool, LocalModelShadowModelPool):
            logger.warning(
                "Used a ShadowModelPool instantiating (already trained) models locally. "
                "Please ensure that the dataset used in LiRA is EXACTLY the one (same samples, "
                "same order) to the one that was used to train the shadow models. "
                "In order to ensure consistency between masks and attack train/test split "
                "for the underlying attack model. "
            )

        # Shadow_model_pool_ attribute has been validated and can now be accessed
        # Store the result in fitted state (_state not to None indicate MIA has been fitted)
        self._state = LiRAState(shadow_model_pool=self.shadow_model_pool)

    def compute_mia_score(self, mia_dataset: MIADataset, dataloader_builder: DataloaderBuilder[BatchT]) -> MIAScore:
        """Score an audit dataset different from the population dataset (non-transductive case).

        - Only offline mode is supported (not online).
            - All shadow models are treated as OUT (== none were trained on audit data).
        - Requires fit_mia() to have been called first.

        cdf comes from leakpro implementation. Unsure this is this signal in Carlini et al paper.

        """

        # Online case not handled for now (needs TrainableShadowModelPool)
        if self.online:
            raise ValueError(
                "online=True is currently not supported in compute_mia_scores(). "
                "Please use fit_compute_mia_score() instead (transductive case)."
            )

        # In the classical "predict" case, LiRA needs to have been fitted first
        if not self.is_fitted:
            raise NotFittedError(f"{self.__class__.__name__} must be fitted first.")

        # Acquire signals & rescale
        target_rescaled_logits, rescaled_shadow_logits = self._acquire_signals(mia_dataset, dataloader_builder)

        # Estimate gaussian parameters
        # (all shadow models assumed to be OUT in offline case => no membership mask filtering)
        mean_out, std_out = estimate_gaussian_shadow_distribution(rescaled_shadow_logits, mask=None)

        # MIA score via 1-sided likelihood test
        pr_in = 0.0
        pr_out = -norm.logcdf(target_rescaled_logits, mean_out, std_out + EPSILON)
        mia_score = pr_in - pr_out

        return mia_score

    def fit_compute_mia_score(self, mia_dataset: MIADataset, dataloader_builder: DataloaderBuilder[BatchT]) -> MIAScore:
        """Fit and score on the same (population) dataset (transductive case)."""

        # Fit (validate the shadow model pool and save it as shadow_model_pool_)
        self.fit_mia(mia_dataset, dataloader_builder)

        # In fit/predict (transductive mode) we assume input mia_dataset is the one that was used to train shadow models
        # TODO check_is_mia_fitted(self)

        # Get membership masks to be able to filter IN/OUT models for each population sample
        membership_mask = self.state.shadow_model_pool.resampling_details.membership_masks_array
        out_mask = 1 - membership_mask

        # Acquire signals & rescale
        target_rescaled_logits, rescaled_shadow_logits = self._acquire_signals(mia_dataset, dataloader_builder)

        # Compute MIA score from signals
        if not self.online:
            # Offline: 1-sided test, filter OUT models (via ShadowModelPool membership mask)
            mean_out, std_out = estimate_gaussian_shadow_distribution(rescaled_shadow_logits, mask=out_mask)
            pr_in = 0.0
            pr_out = -norm.logcdf(target_rescaled_logits, mean_out, std_out + EPSILON)
        else:
            # Online: 2-sided test, IN vs OUT
            # MIA Score = log( P(y|IN) / P(y|OUT) ) = logPDF(IN) - logPDF(OUT)
            mean_in, std_in = estimate_gaussian_shadow_distribution(rescaled_shadow_logits, mask=membership_mask)
            mean_out, std_out = estimate_gaussian_shadow_distribution(rescaled_shadow_logits, mask=out_mask)
            pr_in = norm.logpdf(target_rescaled_logits, mean_in, std_in + EPSILON)
            pr_out = norm.logpdf(target_rescaled_logits, mean_out, std_out + EPSILON)

        mia_score = pr_in - pr_out

        return mia_score
