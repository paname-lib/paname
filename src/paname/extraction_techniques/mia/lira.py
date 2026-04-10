# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

import logging
from dataclasses import dataclass
from typing import Generic, TypeVar

import numpy as np
from scipy.stats import norm
from sklearn.exceptions import NotFittedError

from paname.config import EPSILON
from paname.extraction_techniques.mia.abstract_onoff_shadow_mia import AbstractONOFFShadowMIA
from paname.extraction_techniques.mia.base import MIAScore
from paname.extraction_techniques.mia.shadow_models.local_model import LocalModelShadowModelPool
from paname.io.dataset import DataloaderBuilder, MIADataset
from paname.signal_extraction.model_wrappers.base import LogitsAndTrueLabelModelWrapper
from paname.signal_extraction.signal_formatting import estimate_gaussian_shadow_distribution, rescale_logits


logger = logging.getLogger(name="paname")

BatchT = TypeVar("BatchT")


@dataclass
class LiRAState:
    """State container for LiRA after fitting.

    Attributes
    ----------
    shadow_model_pool : LocalModelShadowModelPool
        The pool of shadow models used for the MIA.
    """

    shadow_model_pool: LocalModelShadowModelPool


class LiRA(AbstractONOFFShadowMIA[BatchT], Generic[BatchT]):
    """
    Likelihood Ratio Attack (LiRA) for Membership Inference.

    LiRA is a statistical test-based attack that uses the likelihood ratio
    (Z-test) to infer membership in a target model's training set.

    Parameters
    ----------
    model_wrapper : LogitsAndTrueLabelModelWrapper
        ModelWrapper providing logits and true labels.
    shadow_model_pool : LocalModelShadowModelPool
        Pool of shadow models for the MIA.
    online : bool, default=False
        If True, enables online mode (only supported for fit_compute_mia_score).

    Attributes
    ----------
    state : LiRAState or None
        The fitted state of LiRA. None if not fitted.

    Notes
    -----
    - Authors: Carlini et al. (2022)
    - Title: Membership Inference Attacks From First Principles
    - MIA Type: Likelihood Ratio Attack (LiRA)
    - Threat Model:
        - Computational cost: (n_shadow + 1) inferences (offline)
        - Signal: LABEL, LOGITS (classifiers only)
        - Data: Population data for calibration
    - Online Mode in only supported with `fit_compute_mia_score` (fit_predict analogy)
    - No hyperparameter tuning, perturbations
    - Adapted from LeakPro

    See Also
    --------
    AbstractONOFFShadowMIA : Base class for ON/OFF shadow model MIAs.
    """

    def __init__(
        self,
        model_wrapper: LogitsAndTrueLabelModelWrapper,
        shadow_model_pool: LocalModelShadowModelPool,
        online: bool = False,
    ):
        super().__init__(model_wrapper, shadow_model_pool, online)
        self._state: LiRAState | None = None

    @property
    def state(self) -> LiRAState:
        """Get the fitted state of the MIA. Raise at runtime if None.

        Returns
        -------
        LiRAState
            The fitted state.

        Raises
        ------
        NotFittedError
            If the MIA has not been fitted.
        """
        if self._state is None:
            raise NotFittedError(
                f"Fitted state of class {LiRAState.__name__} is None. " "MIA probably has not been fitted."
            )
        return self._state

    def fit_mia(
        self,
        mia_dataset: MIADataset,
        dataloader_builder: DataloaderBuilder[BatchT],
    ) -> None:
        """Fit the MIA using the provided dataset.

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
        at __init__ or eventually fit with TrainableShadowModelPool) and the shadow training dataset
        (MIADataset argument).

        For example we could save here statistics on the rescaled logits (e.g. intra/inter variance ...) that
        we could leverage to assess the ShadowModelPool relevance (distribution shift) at inference.
        """
        # Shadow Model Pool consistency checks & warnings
        self.shadow_model_pool.assert_same_training_dataset_size(mia_dataset)
        self._warn_if_local_shadow_pool()

        self._state = LiRAState(shadow_model_pool=self.shadow_model_pool)

    def _compute_lira_score(
        self,
        target_rescaled_logits: np.ndarray,
        shadow_rescaled_logits: np.ndarray,
        out_mask: np.ndarray | None,
    ) -> MIAScore:
        """Compute LiRA score from pre-computed signals via Gaussian estimation.

        Parameters
        ----------
        target_rescaled_logits : np.ndarray
            Rescaled logits from the target model. Shape: ``(n_samples,)``.
        shadow_rescaled_logits : np.ndarray
            Rescaled logits from shadow models. Shape: ``(n_shadow, n_samples)``.
        out_mask : np.ndarray or None
            Boolean mask selecting OUT shadow models per sample.
            Shape: ``(n_shadow, n_samples)``. If None, all models are treated as OUT.

        Returns
        -------
        MIAScore
            Membership inference score.

        Notes
        -----
        - Online mode uses a 2-sided test: log(P(y|IN) / P(y|OUT)) = logPDF(IN) - logPDF(OUT).
        - Offline mode uses a 1-sided test: -logCDF(y|OUT), with pr_in = 0.
        """
        if self.online and out_mask is not None:
            # Online: 2-sided test, IN vs OUT
            mean_in, std_in = estimate_gaussian_shadow_distribution(shadow_rescaled_logits, mask=~out_mask)
            mean_out, std_out = estimate_gaussian_shadow_distribution(shadow_rescaled_logits, mask=out_mask)
            pr_in = norm.logpdf(target_rescaled_logits, mean_in, std_in + EPSILON)
            pr_out = norm.logpdf(target_rescaled_logits, mean_out, std_out + EPSILON)
        else:
            # Offline: 1-sided test (logCDF), all models treated as OUT
            mean_out, std_out = estimate_gaussian_shadow_distribution(shadow_rescaled_logits, mask=out_mask)
            pr_in = 0.0
            pr_out = -norm.logcdf(target_rescaled_logits, mean_out, std_out + EPSILON)

        return pr_in - pr_out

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
            If the MIA has not been fitted.

        Notes
        -----
        - Only offline mode is supported.
        - All shadow models are treated as OUT (not trained on audit data).
        - Uses a one-sided likelihood test.
        """

        # In the classical "predict" case, LiRA needs to have been fitted first
        if not self.is_fitted:
            raise NotFittedError(f"{self.__class__.__name__} must be fitted first.")

        # Online case not handled for now (needs TrainableShadowModelPool not yet implemented)
        if self.online:
            raise ValueError(
                "online=True is currently not supported in compute_mia_score(). "
                "Use fit_compute_mia_score() for the transductive case."
            )

        # Acquire signals & rescale
        target_rescaled_logits, shadow_rescaled_logits, _ = self._acquire_signals(
            mia_dataset, dataloader_builder, rescale_logits
        )

        # All shadow models assumed to be OUT in offline case => no membership mask filtering
        return self._compute_lira_score(target_rescaled_logits, shadow_rescaled_logits, out_mask=None)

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

        out_mask = ~self.shadow_model_pool.resampling_details.membership_masks_array

        # Acquire signals & rescale
        target_rescaled_logits, shadow_rescaled_logits, _ = self._acquire_signals(
            mia_dataset, dataloader_builder, rescale_logits
        )

        return self._compute_lira_score(target_rescaled_logits, shadow_rescaled_logits, out_mask=out_mask)
