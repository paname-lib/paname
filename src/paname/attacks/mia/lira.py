# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT
import logging
from dataclasses import dataclass
from typing import Generic, TypeVar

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
EPSILON = 1e-30  # Small constant to avoid division by zero


@dataclass
class LiRAState:
    """State container for LiRA attack after fitting.

    Attributes
    ----------
    shadow_model_pool : LocalModelShadowModelPool
        The pool of shadow models used for the attack.
    """

    shadow_model_pool: LocalModelShadowModelPool


class LiRA(AbstractONOFFShadowMIA[BatchT], Generic[BatchT]):
    """
    Likelihood Ratio Attack (LiRA) for Membership Inference.

    LiRA is a statistical test-based attack that uses the likelihood ratio
    (Z-test) to infer membership in a target model's training set.

    Parameters
    ----------
    estimator : LogitsAndTrueLabelEstimator
        Estimator providing logits and true labels.
    shadow_model_pool : LocalModelShadowModelPool
        Pool of shadow models for the attack.
    online : bool, default=False
        If True, enables online mode (only supported for fit_predict).

    Attributes
    ----------
    state : LiRAState or None
        The fitted state of the attack. None if not fitted.

    Notes
    -----
    - Authors: Carlini et al. (2022)
    - Title: Membership Inference Attacks From First Principles
    - Attack Type: Likelihood Ratio Attack (LiRA)
    - Threat Model:
        - Computational cost: (n_shadow + 1) inferences (offline)
        - Signal: LABEL, LOGITS (classifiers only)
        - Data: Population data for calibration
    - Online Mode in only supported with `fit_compute_mia_score` (fit_predict analogy)
    - No hyperparameter tuning, perturbations
    - Adapted from LeakPro

    See Also
    --------
    AbstractONOFFShadowMIA : Base class for ON/OFF shadow model attacks.
    """

    def __init__(
        self,
        estimator: LogitsAndTrueLabelEstimator,
        shadow_model_pool: LocalModelShadowModelPool,
        online: bool = False,
    ):
        super().__init__(estimator, shadow_model_pool, online)
        self._state: LiRAState | None = None

    @property
    def state(self) -> LiRAState:
        """Get the fitted state of the attack. Raise at runtime if None.

        Returns
        -------
        LiRAState
            The fitted state.

        Raises
        ------
        NotFittedError
            If the attack has not been fitted.
        """
        if self._state is None:
            raise NotFittedError(
                f"Fitted state of class {LiRAState.__name__} is None. " "MIA probably has not been fitted."
            )
        return self._state

    @property
    def is_fitted(self) -> bool:
        """Check if the attack has been fitted.

        Returns
        -------
        bool
            True if fitted, False otherwise.
        """
        return self._state is not None

    def _acquire_signals(
        self,
        mia_dataset: MIADataset,
        dataloader_builder: DataloaderBuilder[BatchT],
    ) -> tuple[np.ndarray, np.ndarray]:
        """Acquire and rescale logits from target and shadow models.

        Parameters
        ----------
        mia_dataset : MIADataset
            Dataset for membership inference.
        dataloader_builder : DataloaderBuilder[BatchT]
            Builder for data loaders.

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            Rescaled logits for target and shadow models.
        """
        logits_extractor = LogitsExtractor()
        true_labels_extractor = TrueLabelExtractor()
        labels = self._get_target_model_signals(mia_dataset, dataloader_builder, true_labels_extractor)
        target_logits = self._get_target_model_signals(mia_dataset, dataloader_builder, logits_extractor)
        shadow_logits = self.state.shadow_model_pool.get_signals(mia_dataset, dataloader_builder, logits_extractor)

        target_rescaled_logits = rescale_logits(target_logits, labels)
        rescaled_shadow_logits = np.stack(
            [rescale_logits(shadow_logits[i], labels) for i in range(self.state.shadow_model_pool.n_shadow)]
        )

        return target_rescaled_logits, rescaled_shadow_logits

    def fit_mia(
        self,
        mia_dataset: MIADataset,
        dataloader_builder: DataloaderBuilder[BatchT],
    ) -> None:
        """Fit the attack using the provided dataset.

        For now with LocalModelShadowModelPool it only
        - validates the shadow model pool against the population dataset.
        - Stores the validated shadow model pool in the fitted state.

        Parameters
        ----------
        mia_dataset : MIADataset
            Dataset for membership inference.
        dataloader_builder : DataloaderBuilder[BatchT]
            Builder for data loaders.

        Notes
        -----
        It is very important to ensure consistency between user trained ShadowModelPool (LocalModelShadowModelPool
        at __init__ or eventually fit with TrainableShadowModelPol) and the shadow training dataset
        (MIADataset argument).

        For example we could save here statistics on the rescaled logits (e.g. intra/inter variance ...) that
        we could leverage to assess the ShadowModelPool relevance (distribution shift) at inference.
        """
        self.shadow_model_pool.assert_same_training_dataset_size(mia_dataset)

        if isinstance(self.shadow_model_pool, LocalModelShadowModelPool):
            logger.warning(
                "Used a ShadowModelPool instantiating (already trained) models locally. "
                "Please ensure that the dataset used in LiRA is EXACTLY the one (same samples, "
                "same order) as the one used to train the shadow models. "
                "This ensures consistency between masks and attack train/test split "
                "for the underlying attack model."
            )

        self._state = LiRAState(shadow_model_pool=self.shadow_model_pool)

    def compute_mia_score(
        self,
        mia_dataset: MIADataset,
        dataloader_builder: DataloaderBuilder[BatchT],
    ) -> MIAScore:
        """Compute membership inference score for a non-transductive dataset.
        Requires fitting the model before.

        Parameters
        ----------
        mia_dataset : MIADataset
            Dataset for membership inference.
        dataloader_builder : DataloaderBuilder[BatchT]
            Builder for data loaders.

        Returns
        -------
        MIAScore
            Membership inference score.

        Raises
        ------
        ValueError
            If online mode is enabled.
        NotFittedError
            If the attack has not been fitted.

        Notes
        -----
        - Only offline mode is supported.
        - All shadow models are treated as OUT (not trained on audit data).
        - Uses a one-sided likelihood test.
        - cdf comes from leakpro implementation. Unsure this is this signal in Carlini et al paper.

        """
        # Online case not handled for now (needs TrainableShadowModelPool not yet implemented)
        if self.online:
            raise ValueError(
                "online=True is currently not supported in compute_mia_score(). "
                "Use fit_compute_mia_score() for the transductive case."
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

    def fit_compute_mia_score(
        self,
        mia_dataset: MIADataset,
        dataloader_builder: DataloaderBuilder[BatchT],
    ) -> MIAScore:
        """Fit and compute membership inference score on the same dataset (transductive).

        Parameters
        ----------
        mia_dataset : MIADataset
            Dataset for membership inference.
        dataloader_builder : DataloaderBuilder[BatchT]
            Builder for data loaders.

        Returns
        -------
        MIAScore
            Membership inference score.

        Notes
        -----
        - In offline mode, uses a one-sided test (OUT models only).
        - In online mode, uses a two-sided test (IN vs OUT).
        """

        # In fit/predict (transductive mode) we assume input mia_dataset is the one that was used to train shadow models
        self.fit_mia(mia_dataset, dataloader_builder)

        if not self.is_fitted:
            raise NotFittedError(f"{self.__class__.__name__} must be fitted first.")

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
