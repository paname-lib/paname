# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

import logging
from dataclasses import dataclass
from functools import partial
from typing import Generic, TypeVar

import numpy as np
from sklearn.exceptions import NotFittedError

from paname.config import DIV_EPSILON
from paname.extraction_techniques.mia.abstract_onoff_shadow_mia import AbstractONOFFShadowMIA
from paname.extraction_techniques.mia.base import MIAScore
from paname.extraction_techniques.mia.shadow_models.local_model import LocalModelShadowModelPool
from paname.io.dataset import DataloaderBuilder, MIADataset
from paname.signal_extraction.model_wrappers.base import LogitsAndTrueLabelModelWrapper
from paname.signal_extraction.signal_formatting import compute_expected_prob, get_confidences


logger = logging.getLogger(name="paname")

BatchT = TypeVar("BatchT")


@dataclass
class RMIAState:
    """State container for RMIA after fitting.

    Attributes
    ----------
    shadow_model_pool : LocalModelShadowModelPool
        The pool of shadow models used for the MIA.
    ratio_z : np.ndarray
        Calibrated likelihood ratios on the population dataset.
    """

    shadow_model_pool: LocalModelShadowModelPool
    ratio_z: np.ndarray


class RMIA(AbstractONOFFShadowMIA[BatchT], Generic[BatchT]):
    """Robust Membership Inference Attack (RMIA).

    RMIA is a statistical test-based attack that uses pairwise likelihood
    ratios to infer membership in a target model's training set.

    Parameters
    ----------
    model_wrapper : LogitsAndTrueLabelModelWrapper
        Model wrapper providing logits and true labels.
    shadow_model_pool : LocalModelShadowModelPool
        Pool of shadow models for the MIA.
    online : bool, default=False
        If True, enables online mode (only supported with ``fit_compute_mia_score``).
    gamma : float, default=2.0
        Threshold for likelihood ratio comparison.
    offline_a : float, default=0.33
        Linear approximation parameter for offline marginal estimation:
        ``p_in ≈ a * p_out + (1 - a)``.
    temperature : float, default=2.0
        Softmax temperature scaling applied to logits.
    z_sample_fraction : float, default=1.0
        Fraction of population (z) points to keep for the pairwise matrix
        (trades memory for precision).
    epsilon : float, default=DIV_EPSILON
        Small constant to avoid division by zero.
    random_state : int or None, default=None
        Seed for reproducible subsampling of ``ratio_z``.

    Attributes
    ----------
    state : RMIAState or None
        The fitted state of RMIA. None if not fitted.

    Notes
    -----
    - Authors: Zarifzadeh, Liu, Shokri (2023)
    - Title: Low-Cost High-Power Membership Inference Attacks
    - MIA Type: Robust Membership Inference Attack (RMIA)
    - Threat Model:
        - Computational cost: (n_shadow + 1) inferences (offline)
        - Signal: LABEL, LOGITS (classifiers only)
        - Data: Population data for calibration
    - Online mode is only supported with ``fit_compute_mia_score`` (fit_predict analogy)
    - No hyperparameter tuning, no perturbations (see RAMIA in the future)
    - Adapted from LeakPro

    See Also
    --------
    AbstractONOFFShadowMIA : Base class for ON/OFF shadow model MIAs.
    LiRA : Likelihood Ratio Attack, a related shadow-model MIA.
    """

    def __init__(
        self,
        model_wrapper: LogitsAndTrueLabelModelWrapper,
        shadow_model_pool: LocalModelShadowModelPool,
        online: bool = False,
        gamma: float = 2.0,
        offline_a: float = 0.33,
        temperature: float = 2.0,
        z_sample_fraction: float = 1.0,
        epsilon: float = DIV_EPSILON,
        random_state: int | None = None,
    ):
        super().__init__(model_wrapper, shadow_model_pool, online)

        self.gamma = gamma
        self.offline_a = offline_a
        self.temperature = temperature
        self.z_sample_fraction = z_sample_fraction
        self.epsilon = epsilon
        self._rng = np.random.default_rng(random_state)
        self._state: RMIAState | None = None

    @property
    def state(self) -> RMIAState:
        """Get the fitted state of the MIA. Raise at runtime if None.

        Returns
        -------
        RMIAState
            The fitted state.

        Raises
        ------
        NotFittedError
            If the MIA has not been fitted.
        """
        if self._state is None:
            raise NotFittedError(
                f"Fitted state of class {RMIAState.__name__} is None. " "MIA probably has not been fitted."
            )
        return self._state

    def _subsample_ratio_z(self, ratio_z: np.ndarray) -> np.ndarray:
        """Subsample reference ratio_z to reduce memory of the pairwise matrix.

        Parameters
        ----------
        ratio_z : np.ndarray
            Likelihood ratios on the population dataset. Shape: ``(n_z,)``.

        Returns
        -------
        np.ndarray
            Subsampled ratios. Same as input if ``z_sample_fraction >= 1.0``.
        """
        if self.z_sample_fraction >= 1.0:
            return ratio_z
        n_z = max(1, int(len(ratio_z) * self.z_sample_fraction))
        idx = self._rng.choice(len(ratio_z), size=n_z, replace=False)
        return ratio_z[idx]

    def _compute_marginal(self, shadow_probs: np.ndarray, mask: np.ndarray | None) -> np.ndarray:
        """Estimate the marginal Pr(x) from shadow model probabilities.

        In practice, ``Pr(x)`` is computed as the empirical mean of
        ``Pr(x | hat{θ}_i)`` over shadow models (cf. RMIA paper).

        Parameters
        ----------
        shadow_probs : np.ndarray
            True-class probabilities from shadow models.
            Shape: ``(n_shadow, n_samples)``.
        mask : np.ndarray or None
            Boolean mask selecting which shadow models contribute per sample.
            Shape: ``(n_shadow, n_samples)``. If None, all models are used.

        Returns
        -------
        np.ndarray
            Estimated marginal probability per sample. Shape: ``(n_samples,)``.

        Notes
        -----
        - In online mode, uses all shadow models directly via ``compute_expected_prob``.
        - In offline mode, estimates ``p(x) = 0.5 * ((1+a)*p_out + (1-a))`` where
          ``p_out`` comes from OUT models only and ``a = offline_a`` (linear
          approximation from the RMIA paper: ``p_in ≈ a*p_out + (1-a)``).
        - In ``compute_mia_score`` (pop Z != audit X): all shadow models are treated
          as OUT (mask=None).
        - In ``fit_compute_mia_score`` (pop Z = audit X): OUT mask is derived from
          the membership masks.
        """
        if self.online:
            return compute_expected_prob(shadow_probs, mask)
        else:
            # Offline: p_in ≈ a*p_out + (1-a), so p(x) = 0.5*(p_in + p_out)
            #        = 0.5 * ((1+a)*p_out + (1-a))
            pr_out = compute_expected_prob(shadow_probs, mask)
            return 0.5 * ((1 + self.offline_a) * pr_out + (1 - self.offline_a))

    def _score_ratios(self, ratio_x: np.ndarray, ratio_z: np.ndarray) -> np.ndarray:
        """Score audit samples by comparing pairwise likelihood ratios.

        Parameters
        ----------
        ratio_x : np.ndarray
            Likelihood ratios for audit samples. Shape: ``(n_audit,)``.
        ratio_z : np.ndarray
            Reference likelihood ratios (calibrated on population). Shape: ``(n_z,)``.

        Returns
        -------
        np.ndarray
            Fraction of reference points where ``ratio_x / ratio_z > gamma``.
            Shape: ``(n_audit,)``.
        """
        return np.array([(r / (ratio_z + self.epsilon) > self.gamma).mean() for r in ratio_x])

    def _confidences_transform(self) -> partial:
        """Return the logits transform callable for RMIA signal acquisition."""
        return partial(get_confidences, temperature=self.temperature)

    def _compute_ratios(
        self, mia_dataset: MIADataset, dataloader_builder: DataloaderBuilder[BatchT], mask: np.ndarray | None
    ) -> np.ndarray:
        """Helper to acquire signals and compute likelihood ratios."""
        target_probs, shadow_probs, _ = self._acquire_signals(
            mia_dataset, dataloader_builder, self._confidences_transform()
        )

        pr_x = self._compute_marginal(shadow_probs, mask=mask)
        ratio = target_probs / (pr_x + self.epsilon)

        return ratio

    def fit_mia(self, mia_dataset: MIADataset, dataloader_builder: DataloaderBuilder[BatchT]) -> None:
        """Calibrate ``ratio_z`` on the population dataset.

        Parameters
        ----------
        mia_dataset : MIADataset
            Population dataset used to calibrate the reference ratios.
        dataloader_builder : DataloaderBuilder[BatchT]
            Builder for data loaders.

        Raises
        ------
        ValueError
            If ``online=True`` (only offline mode is supported for this workflow).

        Notes
        -----
        Only offline mode is supported. For online mode, use
        ``fit_compute_mia_score`` instead.

        It is critical to ensure consistency between the shadow model pool
        training dataset and the ``mia_dataset`` provided here.
        """

        # No online for now as we don't handle it in compute_mia_score
        if self.online:
            raise ValueError(
                "fit_mia()/compute_mia_score() workflow is only used in offline mode for RMIA. "
                "For online mode use fit_compute_mia_score()"
            )

        # Shadow Model Pool consistency checks & warnings
        self.shadow_model_pool.assert_same_training_dataset_size(mia_dataset)
        self._warn_if_local_shadow_pool()

        # Acquire signals & compute ratios on population dataset (Z = X here, so no membership mask)
        ratio_z = self._compute_ratios(mia_dataset, dataloader_builder, mask=None)

        # Subsample the z if relevant (subsampled in paper)
        self._state = RMIAState(
            shadow_model_pool=self.shadow_model_pool,
            ratio_z=self._subsample_ratio_z(ratio_z),
        )

        logger.info(
            "RMIA fitted: ratio_z calibrated on population dataset "
            f"({self.shadow_model_pool.n_shadow} shadow models, {len(mia_dataset)} samples)."
        )

    def fit_compute_mia_score(self, mia_dataset: MIADataset, dataloader_builder: DataloaderBuilder[BatchT]) -> MIAScore:
        """Fit and compute membership inference score on the same dataset (transductive).

        Parameters
        ----------
        mia_dataset : MIADataset
            Dataset for membership inference (assumed to be the same as the
            shadow model training dataset).
        dataloader_builder : DataloaderBuilder[BatchT]
            Builder for data loaders.

        Returns
        -------
        MIAScore
            Membership inference scores. Shape: ``(n_samples,)``.

        Notes
        -----
        - In offline mode, uses OUT-only shadow models to estimate the marginal.
        - In online mode, uses all shadow models directly.
        - The original paper requires z and x to be independent (no overlap).
          Here, since population Z = audit X, each sample compares against itself
          once, introducing a small bias that does not affect member/non-member
          ranking.
        """

        # Shadow Model Pool consistency checks & warnings
        # In fit/predict (transductive mode) we assume input mia_dataset is the one that was used to train shadow models
        self.shadow_model_pool.assert_same_training_dataset_size(mia_dataset)
        self._warn_if_local_shadow_pool()

        # Masks depends on the choice of offline/online mode.
        if self.online:
            # Online-case : leverage all shadow_models directly to estimate the marginal (p(x))
            mask = None
        else:
            # Offline-case : artificially leverage only OUT shadow_models to estimate the marginal (p_out)
            membership_mask = self.shadow_model_pool.resampling_details.membership_masks_array
            mask = ~membership_mask

        # Compute ratio_x using the membership mask
        ratio_x = self._compute_ratios(mia_dataset, dataloader_builder, mask=mask)

        # ratio_z, subsampled (assumption : population Z = audit X here, or a subset)
        ratio_z = self._subsample_ratio_z(ratio_x)

        # Save the state so that RMIA is considered fitted now.
        self._state = RMIAState(
            shadow_model_pool=self.shadow_model_pool,
            ratio_z=ratio_z,
        )

        # Score all audit samples (full ratio_x) against the reference set ratio_z.
        # NOTE: the original paper requires z and x to be independent (no overlap).
        # Here, since population Z = audit X each sample compares against itself once,
        # introducing a small bias that does not affect member/non-member ranking.
        # We could remove the self-comparison if needed (not done yet).
        score_mia = self._score_ratios(ratio_x, ratio_z)

        return score_mia

    def compute_mia_score(self, mia_dataset: MIADataset, dataloader_builder: DataloaderBuilder[BatchT]) -> MIAScore:
        """Score an audit dataset different from the population dataset (non-transductive).

        Parameters
        ----------
        mia_dataset : MIADataset
            Audit dataset to score (disjoint from the population dataset).
        dataloader_builder : DataloaderBuilder[BatchT]
            Builder for data loaders.

        Returns
        -------
        MIAScore
            Membership inference scores. Shape: ``(n_samples,)``.

        Raises
        ------
        NotFittedError
            If the MIA has not been fitted via ``fit_mia``.
        ValueError
            If ``online=True`` (not supported for this workflow).

        Notes
        -----
        - Only offline mode is supported.
        - All shadow models are treated as OUT (none were trained on the audit data).
        - Requires ``fit_mia`` to have been called first to calibrate ``ratio_z``.
        """

        if not self.is_fitted:
            raise NotFittedError(f"{self.__class__.__name__} must be fitted first.")

        # Online case not handled for now (needs TrainableShadowModelPool)
        if self.online:
            raise ValueError(
                "online=True is currently not supported in compute_mia_score(). "
                "Please use fit_compute_mia_score() instead (transductive case)."
            )

        # Get ratio_z from state (calibrated on population dataset)
        ratio_z = self.state.ratio_z

        # Compute ratio_x on audit data
        # Offline case only : all shadow models assumed to be OUT
        # So no membership mask filtering when computing pr_x
        ratio_x = self._compute_ratios(mia_dataset, dataloader_builder, mask=None)

        # Score against fitted ratio_z
        score_mia = self._score_ratios(ratio_x, ratio_z)

        return score_mia
