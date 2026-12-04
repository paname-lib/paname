# SPDX-FileCopyrightText: 2026 PANAME Consortium (ANSSI, CNIL, Inria and PEReN)
#
# SPDX-License-Identifier: MIT

"""Robust Membership Inference Attack (RMIA).

This module provides :class:`RMIA`, a high-power statistical MIA that compares
the likelihood ratio of a target sample against a reference population, making
it robust to distribution shifts. A pool of shadow models is used to estimate
the marginal probability of each sample.
"""

import logging
import warnings
from dataclasses import dataclass
from functools import partial
from typing import Generic

import numpy as np
from sklearn.exceptions import NotFittedError

from paname.config import DIV_EPSILON
from paname.extraction_techniques.mia.likelihood_ratio import AbstractLikelihoodRatioMIA
from paname.extraction_techniques.mia.shadow_model_pool.local_model import LocalModelShadowModelPool
from paname.io.dataset import DataloaderBuilder, PanameDataset
from paname.signal_extraction.model_wrappers.base import LogitsAndTrueLabelModelWrapper
from paname.typing import ArraySignal, DataT, LabelSignal, MIAScore


logger = logging.getLogger(__name__)


@dataclass
class RMIAState:
    """State container for RMIA after fitting.

    The container holds:

    - ``shadow_model_pool``: the pool of shadow models used for the MIA.
    - ``ratio_z``: calibrated likelihood ratios on the population dataset.
    """

    shadow_model_pool: LocalModelShadowModelPool
    ratio_z: np.ndarray


class RMIA(AbstractLikelihoodRatioMIA[DataT], Generic[DataT]):
    r"""
    Robust Membership Inference Attack (RMIA).

    RMIA is a high-power statistical MIA that compares the likelihood ratio of
    a target sample against the likelihood ratios of a reference population.
    It is designed to be robust to distribution shifts and provides stronger
    privacy signals than standard shadow attacks in low-false-positive regimes.

    **Overview**

    The extraction technique defines a ratio :math:`R(x)` between the target model's confidence
    on sample :math:`x` and the expected confidence across the data distribution
    (the marginal). The final score is the fraction of reference samples :math:`z`
    from a population :math:`Z` that have a significantly lower ratio than
    the target sample.

    .. note::
        **Reference:**
        Zarifzadeh, S., Liu, R., & Shokri, R. (2023).
        *Low-Cost High-Power Membership Inference Attacks*.
        `arXiv:2312.03262 <https://arxiv.org/pdf/2312.03262>`_

    **Mathematical Principle**

    1. **Likelihood Ratio**: For any sample :math:`x`, we compute:

       .. math::
          R(x) = \frac{P(y|x, \theta_{target})}{Pr(x)}

       Where :math:`Pr(x)` is the marginal probability estimated via shadow models.

    2. **Marginal Estimation**:
       In **online** mode, :math:`Pr(x)` is the average probability across all
       shadow models. In **offline** mode (where we only have "OUT" models),
       it is approximated using the linear relationship:

       .. math::
          Pr(x) \approx \frac{1}{2} \left( (1 + a) P_{out}(x) + (1 - a) \right)

    3. **Pairwise Scoring**: The membership score is the probability that the
       target ratio exceeds the reference ratios scaled by :math:`\gamma`:

       .. math::
          S(x) = \frac{1}{|Z|} \sum_{z \in Z} \mathbb{I}\left( R(x) > \gamma \cdot R(z) \right)

    **Threat Model**

    +-----------------------+-------------------------------------------------------+
    | Attribute             | Description                                           |
    +=======================+=======================================================+
    | **Knowledge**         | Black-box (Logits required)                           |
    +-----------------------+-------------------------------------------------------+
    | **Signal**            | True-class Probabilities (Softmax/Temperature scaled) |
    +-----------------------+-------------------------------------------------------+
    | **Computation**       | High (:math:`N` shadow models training)               |
    +-----------------------+-------------------------------------------------------+
    | **Data Requirements** | Population data :math:`Z` for calibration             |
    +-----------------------+-------------------------------------------------------+

    Parameters
    ----------
    model_wrapper : LogitsAndTrueLabelModelWrapper
        Model wrapper providing logits and true labels.
    shadow_model_pool : LocalModelShadowModelPool
        Pool of shadow models used for the MIA.
    online : bool, default=False
        If ``True``, leverages "IN" shadow models for precise marginal estimation.
    gamma : float, default=2.0
        The scaling factor for the pairwise comparison.
    offline_a : float, default=0.33
        The slope parameter used to approximate :math:`P_{in}` from :math:`P_{out}`
        in offline mode.
    temperature : float, default=2.0
        Softmax temperature scaling applied to logits before scoring.
    z_sample_fraction : float, default=1.0
        Fraction of population points :math:`z` to keep to reduce memory usage.
    seed : int or None, default=None
        Seed used to subsample the reference population.

    See Also
    --------
    :class:`~paname.extraction_techniques.mia.lira.LiRA` :
        A related parametric shadow-model technique.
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
        seed: int | None = None,
        random_state: int | None = None,
    ):
        super().__init__(model_wrapper, shadow_model_pool, online)

        if seed is not None and random_state is not None:
            raise ValueError("Pass only 'seed'; 'random_state' is a deprecated alias.")
        if random_state is not None:
            warnings.warn("'random_state' is deprecated; use 'seed' instead.", DeprecationWarning, stacklevel=2)
            seed = random_state

        self.gamma = gamma
        self.offline_a = offline_a
        self.temperature = temperature
        self.z_sample_fraction = z_sample_fraction
        self.epsilon = epsilon
        self.seed = seed
        self._rng = np.random.default_rng(seed)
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
                f"Fitted state of class {RMIAState.__name__} is None. MIA probably has not been fitted."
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

    @staticmethod
    def _score_ratios(ratio_x: np.ndarray, ratio_z: np.ndarray, epsilon: float, gamma: float) -> np.ndarray:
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
        return np.array([(r / (ratio_z + epsilon) > gamma).mean() for r in ratio_x])

    @staticmethod
    def _get_confidences(logits: np.ndarray, labels: np.ndarray, temperature: float = 1.0) -> np.ndarray:
        """Convert logits to true-class probabilities (confidences).

        Parameters
        ----------
        logits : np.ndarray
            Raw logits. Shape: ``(n_samples, n_classes)``.
        labels : np.ndarray
            True class indices. Shape: ``(n_samples,)``.
        temperature : float, default=1.0
            Softmax temperature scaling.

        Returns
        -------
        np.ndarray
            Probability of the true class per sample. Shape: ``(n_samples,)``.
        """
        # applying softmax
        scaled = logits / temperature
        shift = scaled - np.max(scaled, axis=1, keepdims=True)
        exps = np.exp(shift)
        probs = exps / np.sum(exps, axis=1, keepdims=True)

        n = probs.shape[0]
        return probs[np.arange(n), labels.astype(int)]

    @staticmethod
    def _compute_expected_prob(probs: np.ndarray, mask: np.ndarray | None) -> np.ndarray:
        """Compute ``E[P(y|x)]`` over shadow models, optionally filtered by mask.

        Parameters
        ----------
        probs : np.ndarray
            True-class probabilities from shadow models.
            Shape: ``(n_shadow, n_samples)``.
        mask : np.ndarray or None
            Boolean mask selecting which shadow models contribute per sample.
            Shape: ``(n_shadow, n_samples)``. If None, all models are used.

        Returns
        -------
        np.ndarray
            Expected probability per sample. Shape: ``(n_samples,)``.
        """
        if mask is None:
            return np.mean(probs, axis=0)

        count = np.sum(mask, axis=0)
        if np.any(count == 0):
            raise ValueError(
                "Invalid shadow membership mask: at least one sample has zero contributing shadow models "
                "for the requested split (IN/OUT), cannot compute expected probability."
            )
        return np.sum(probs * mask, axis=0) / count

    @staticmethod
    def _compute_marginal(
        shadow_probs: np.ndarray, mask: np.ndarray | None, online: bool, offline_a: float
    ) -> np.ndarray:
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
        if online:
            return RMIA._compute_expected_prob(shadow_probs, mask)
        else:
            # Offline: p_in ≈ a*p_out + (1-a), so p(x) = 0.5*(p_in + p_out)
            #        = 0.5 * ((1+a)*p_out + (1-a))
            pr_out = RMIA._compute_expected_prob(shadow_probs, mask)
            return 0.5 * ((1 + offline_a) * pr_out + (1 - offline_a))

    @staticmethod
    def _compute_ratios_from_signals(
        target_logits: ArraySignal,
        shadow_logits: tuple[ArraySignal, ...],
        labels: LabelSignal,
        mask: np.ndarray | None,
        temperature: float,
        online: bool,
        offline_a: float,
        epsilon: float,
    ) -> np.ndarray:
        """Compute likelihood ratios from pre-computed raw signals.

        Logits are first turned into true-class confidences (softmax with temperature, a cheap
        transform applied here rather than cached), then divided by the marginal estimated from
        shadow models.

        Parameters
        ----------
        target_logits : np.ndarray
            Raw logits from the target model. Shape: ``(n_samples, n_classes)``.
        shadow_logits : np.ndarray
            Raw logits from shadow models. Shape: ``(n_shadow, n_samples, n_classes)``.
        labels : np.ndarray
            True class labels. Shape: ``(n_samples,)``.
        mask : np.ndarray or None
            Boolean mask selecting which shadow models contribute per sample.
            Shape: ``(n_shadow, n_samples)``. If None, all models are used.

        Returns
        -------
        np.ndarray
            Likelihood ratios per sample. Shape: ``(n_samples,)``.
        """
        confidences_transform = partial(RMIA._get_confidences, temperature=temperature)
        target_probs = confidences_transform(target_logits, labels)
        shadow_probs = np.stack([confidences_transform(shadow_logits[i], labels) for i in range(len(shadow_logits))])

        pr_x = RMIA._compute_marginal(shadow_probs, mask=mask, online=online, offline_a=offline_a)
        ratio = target_probs / (pr_x + epsilon)

        return ratio

    @staticmethod
    def compute_mia_score_from_signals(  # pylint: disable=arguments-differ
        target_logits: ArraySignal,
        shadow_logits: tuple[ArraySignal, ...],
        labels: LabelSignal,
        ratio_z: np.ndarray,
        temperature: float,
        online: bool,
        offline_a: float,
        gamma: float,
        epsilon: float,
    ) -> MIAScore:
        """Compute RMIA score from pre-computed raw signals (offline, non-transductive).

        Uses precomputed reference ratios (``ratio_z``) calibrated on the population
        dataset, without accessing an instance of the extraction technique. All shadow models are treated
        as OUT, as in ``compute_mia_score``.

        Parameters
        ----------
        target_logits : np.ndarray
            Raw logits from the target model on audit samples. Shape: ``(n_samples, n_classes)``.
        shadow_logits : np.ndarray
            Raw logits from shadow models on audit samples. Shape: ``(n_shadow, n_samples, n_classes)``.
        labels : np.ndarray
            True class labels of audit samples. Shape: ``(n_samples,)``.
        ratio_z : np.ndarray
            Reference likelihood ratios calibrated on the population dataset by
            ``fit_mia`` and stored in ``RMIAState.ratio_z``. Shape: ``(n_z,)``.
            Pass these precomputed ratios explicitly to score without accessing
            an instance of the technique or loading models.

        Returns
        -------
        MIAScore
            Membership inference scores. Shape: ``(n_samples,)``.
        """
        ratio_x = RMIA._compute_ratios_from_signals(
            target_logits,
            shadow_logits,
            labels,
            mask=None,
            temperature=temperature,
            online=online,
            offline_a=offline_a,
            epsilon=epsilon,
        )
        return RMIA._score_ratios(ratio_x, ratio_z, epsilon=epsilon, gamma=gamma)

    def fit_mia(self, mia_dataset: PanameDataset, dataloader_builder: DataloaderBuilder[DataT]) -> None:
        """Calibrate ``ratio_z`` on the population dataset.

        Parameters
        ----------
        mia_dataset : PanameDataset
            Population dataset used to calibrate the reference ratios.
        dataloader_builder : DataloaderBuilder[DataT]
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
        target_logits, shadow_logits, labels = self._acquire_signals(mia_dataset, dataloader_builder)
        ratio_z = self._compute_ratios_from_signals(
            target_logits,
            shadow_logits,
            labels,
            mask=None,
            temperature=self.temperature,
            online=self.online,
            offline_a=self.offline_a,
            epsilon=self.epsilon,
        )

        # Subsample the z if relevant (subsampled in paper)
        self._state = RMIAState(
            shadow_model_pool=self.shadow_model_pool,
            ratio_z=self._subsample_ratio_z(ratio_z),
        )

        logger.info(
            ("RMIA fitted: ratio_z calibrated on population dataset (n_shadow=%d, n_samples=%d)."),
            self.shadow_model_pool.n_shadow,
            len(mia_dataset),
        )

    def fit_compute_mia_score(
        self, mia_dataset: PanameDataset, dataloader_builder: DataloaderBuilder[DataT]
    ) -> MIAScore:
        """Fit and compute membership inference score on the same dataset (transductive).

        Parameters
        ----------
        mia_dataset : PanameDataset
            Dataset for membership inference (assumed to be the same as the
            shadow model training dataset).
        dataloader_builder : DataloaderBuilder[DataT]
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
        # ratio_x = _compute_ratios(mia_dataset, dataloader_builder, mask=mask)
        target_logits, shadow_logits, labels = self._acquire_signals(mia_dataset, dataloader_builder)
        ratio_x = self._compute_ratios_from_signals(
            target_logits,
            shadow_logits,
            labels,
            mask=mask,
            temperature=self.temperature,
            epsilon=self.epsilon,
            online=self.online,
            offline_a=self.offline_a,
        )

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
        score_mia = self._score_ratios(ratio_x, ratio_z, epsilon=self.epsilon, gamma=self.gamma)

        return score_mia

    def compute_mia_score(self, mia_dataset: PanameDataset, dataloader_builder: DataloaderBuilder[DataT]) -> MIAScore:
        """Score an audit dataset different from the population dataset (non-transductive).

        Parameters
        ----------
        mia_dataset : PanameDataset
            Audit dataset to score (disjoint from the population dataset).
        dataloader_builder : DataloaderBuilder[DataT]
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

        # Acquire raw signals on audit data and score against fitted ratio_z.
        # Compute ratio_x on audit data
        # Offline case only : all shadow models assumed to be OUT
        # So no membership mask filtering when computing pr_x

        target_logits, shadow_logits, labels = self._acquire_signals(mia_dataset, dataloader_builder)
        return self.compute_mia_score_from_signals(
            target_logits,
            shadow_logits,
            labels,
            self.state.ratio_z,
            self.temperature,
            self.online,
            self.offline_a,
            self.gamma,
            self.epsilon,
        )
