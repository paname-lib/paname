# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

r"""Ratio-based calibration strategy (RMIA).

Implements the calibration used by Zarifzadeh et al., *Low-Cost High-Power
Membership Inference Attacks* (arXiv:2303.17563). For each sample :math:`x`,
the strategy computes a likelihood ratio
:math:`R(x) = P(y\mid x, \theta_{\text{target}}) / \mathrm{Pr}(x)` and
returns the fraction of reference ratios that fall below ``ratio_x / gamma``.

In offline mode the marginal :math:`\mathrm{Pr}(x)` is approximated by
``0.5 * ((1+a) * p_out + (1-a))`` (linear paper approximation). In online
mode the marginal is the empirical mean of all shadow probabilities.

This module owns the RMIA-specific algebra:
- :func:`softmax`, :func:`get_confidences` — turn logits into true-class
  probabilities,
- :func:`compute_expected_prob` — masked mean over shadow models.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

from paname.config import DIV_EPSILON
from paname.extraction_techniques.mia.base import MIAScore
from paname.extraction_techniques.mia.calibrated_likelihood_mia import CalibrationState


logger = logging.getLogger(name="paname")


@dataclass(frozen=True)
class RatioCalibrationState(CalibrationState):
    """RMIA calibration state.

    Attributes
    ----------
    ratio_z : np.ndarray
        Calibrated likelihood ratios on the population dataset.
        Shape ``(n_z,)``.
    """

    ratio_z: np.ndarray


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Numerically stable softmax with temperature scaling.

    Parameters
    ----------
    logits : np.ndarray
        Raw logits. Shape ``(n_samples, n_classes)``.
    temperature : float, default=1.0
        Higher values produce softer distributions.

    Returns
    -------
    np.ndarray
        Probability distributions. Shape ``(n_samples, n_classes)``.
    """
    scaled = logits / temperature
    shift = scaled - np.max(scaled, axis=1, keepdims=True)
    exps = np.exp(shift)
    return exps / np.sum(exps, axis=1, keepdims=True)


def get_confidences(logits: np.ndarray, labels: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Convert logits to true-class probabilities.

    Parameters
    ----------
    logits : np.ndarray
        Raw logits. Shape ``(n_samples, n_classes)``.
    labels : np.ndarray
        True class indices. Shape ``(n_samples,)``.
    temperature : float, default=1.0
        Softmax temperature scaling.

    Returns
    -------
    np.ndarray
        Probability of the true class per sample. Shape ``(n_samples,)``.
    """
    probs = softmax(logits, temperature)
    n = probs.shape[0]
    return probs[np.arange(n), labels.astype(int)]


def compute_expected_prob(probs: np.ndarray, mask: np.ndarray | None) -> np.ndarray:
    """Compute ``E[P(y|x)]`` over shadow models, optionally filtered by mask.

    Parameters
    ----------
    probs : np.ndarray
        True-class probabilities from shadow models. Shape ``(n_shadow, n_samples)``.
    mask : np.ndarray or None
        Boolean mask selecting which shadow models contribute per sample.
        Shape ``(n_shadow, n_samples)``. If None, all models are used.

    Returns
    -------
    np.ndarray
        Expected probability per sample. Shape ``(n_samples,)``.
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


class RatioCalibration:
    r"""RMIA-style ratio calibration strategy.

    Parameters
    ----------
    online : bool, default=False
        If True, the marginal :math:`\mathrm{Pr}(x)` uses all shadow models;
        otherwise approximated from OUT-only shadows via
        :math:`0.5 \cdot ((1+a)\,p_{out} + (1-a))`.
    gamma : float, default=2.0
        Scaling factor used in the pairwise comparison
        ``ratio_x / ratio_z > gamma``.
    offline_a : float, default=0.33
        Linear-approximation slope for ``p_in ≈ a * p_out + (1 - a)``.
    temperature : float, default=2.0
        Softmax temperature applied to logits.
    z_sample_fraction : float, default=1.0
        Subsampling fraction for the reference set Z (memory control).
    epsilon : float, default=:data:`paname.config.DIV_EPSILON`
        Numerical safety in ratio divisions.
    random_state : int or None
        Seed for reproducible subsampling.

    See Also
    --------
    :class:`paname.extraction_techniques.mia.calibrated_likelihood_mia.CalibratedLikelihoodMIA`
        The orchestrator that drives this strategy.
    """

    requires_calibration_signals: bool = True

    def __init__(
        self,
        online: bool = False,
        gamma: float = 2.0,
        offline_a: float = 0.33,
        temperature: float = 2.0,
        z_sample_fraction: float = 1.0,
        epsilon: float = DIV_EPSILON,
        random_state: int | None = None,
    ):
        self.online = online
        self.gamma = gamma
        self.offline_a = offline_a
        self.temperature = temperature
        self.z_sample_fraction = z_sample_fraction
        self.epsilon = epsilon
        self._rng = np.random.default_rng(random_state)

    def signal_transform(self, logits: np.ndarray, labels: np.ndarray) -> np.ndarray:
        return get_confidences(logits, labels, temperature=self.temperature)

    def _compute_marginal(self, shadow_probs: np.ndarray, mask: np.ndarray | None) -> np.ndarray:
        if self.online:
            return compute_expected_prob(shadow_probs, mask)
        pr_out = compute_expected_prob(shadow_probs, mask)
        return 0.5 * ((1 + self.offline_a) * pr_out + (1 - self.offline_a))

    def _ratio(self, target_signal: np.ndarray, shadow_signals: np.ndarray, mask: np.ndarray | None) -> np.ndarray:
        pr_x = self._compute_marginal(shadow_signals, mask=mask)
        return target_signal / (pr_x + self.epsilon)

    def _score_ratios(self, ratio_x: np.ndarray, ratio_z: np.ndarray) -> np.ndarray:
        return np.array([(r / (ratio_z + self.epsilon) > self.gamma).mean() for r in ratio_x])

    def _subsample(self, ratio_z: np.ndarray) -> np.ndarray:
        if self.z_sample_fraction >= 1.0:
            return ratio_z
        n_z = max(1, int(len(ratio_z) * self.z_sample_fraction))
        idx = self._rng.choice(len(ratio_z), size=n_z, replace=False)
        return ratio_z[idx]

    def fit(
        self,
        target_signal: np.ndarray | None,
        shadow_signals: np.ndarray | None,
        out_mask: np.ndarray | None,
    ) -> RatioCalibrationState:
        # In the non-transductive fit_mia path the calibration dataset is
        # disjoint from the audit set: all shadows are treated as OUT (mask=None).
        if self.online:
            raise ValueError(
                "fit_mia()/compute_mia_score() workflow is only used in offline mode for RatioCalibration. "
                "For online mode use fit_compute_mia_score()."
            )
        if target_signal is None or shadow_signals is None:
            raise ValueError("RatioCalibration requires calibration signals; got None.")
        ratio_z = self._ratio(target_signal, shadow_signals, mask=None)
        ratio_z = self._subsample(ratio_z)
        logger.info(
            "RatioCalibration fitted: ratio_z calibrated on %d samples across %d shadow models.",
            target_signal.shape[0],
            shadow_signals.shape[0],
        )
        return RatioCalibrationState(ratio_z=ratio_z)

    def score(
        self,
        target_signal: np.ndarray,
        shadow_signals: np.ndarray,
        out_mask: np.ndarray | None,
        state: CalibrationState,
    ) -> MIAScore:
        if not isinstance(state, RatioCalibrationState):
            raise TypeError(f"Expected RatioCalibrationState, got {type(state).__name__}")
        ratio_x = self._ratio(target_signal, shadow_signals, mask=out_mask)
        return self._score_ratios(ratio_x, state.ratio_z)

    def fit_and_score(
        self,
        target_signal: np.ndarray,
        shadow_signals: np.ndarray,
        out_mask: np.ndarray | None,
    ) -> tuple[RatioCalibrationState, MIAScore]:
        """Transductive case: compute ``ratio_x`` once and use it as both the
        scored set and the (subsampled) reference set ``ratio_z``."""
        # online: marginal from all shadows; offline: OUT-only marginal.
        mask = None if self.online else out_mask
        ratio_x = self._ratio(target_signal, shadow_signals, mask=mask)
        ratio_z = self._subsample(ratio_x)
        scores = self._score_ratios(ratio_x, ratio_z)
        # NOTE: in the transductive case (Z = X) each sample compares against
        # itself once, introducing a small bias that does not affect ranking.
        return RatioCalibrationState(ratio_z=ratio_z), scores
