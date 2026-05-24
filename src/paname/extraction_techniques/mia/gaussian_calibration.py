# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

r"""Gaussian-likelihood calibration strategy (LiRA).

Implements the calibration used by Carlini et al., *Membership Inference Attacks
From First Principles* (arXiv:2112.03570). The strategy assumes per-sample
rescaled logits follow a Gaussian distribution across shadow models. Offline
mode scores with the negative log-survival; online mode scores with the
log-likelihood ratio between IN and OUT Gaussians.

This module owns the LiRA-specific algebra:
- :func:`rescale_logits` — turns raw logits into ``log p_true − log p_wrong``.
- :func:`estimate_gaussian_shadow_distribution` — per-sample (mean, std) from
  shadow scores under an optional mask.

Both functions are public so they can be unit-tested in isolation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import norm

from paname.config import EPSILON
from paname.extraction_techniques.mia.base import MIAScore
from paname.extraction_techniques.mia.calibrated_likelihood_mia import CalibrationState


@dataclass(frozen=True)
class GaussianCalibrationState(CalibrationState):
    """LiRA has no precomputed calibration state — the Gaussian is fit per call."""


def rescale_logits(logits: np.ndarray, labels: np.ndarray) -> np.ndarray:
    r"""Rescale logits to ``log(p_true) - log(p_wrong)``.

    Converts raw logits into a scalar signal per sample that measures how much
    the model favours the true class over all other classes.

    Parameters
    ----------
    logits : np.ndarray
        Raw model logits. Shape ``(n_samples, n_classes)`` or
        ``(n_samples, 1)`` for binary classification.
    labels : np.ndarray
        True class indices. Shape ``(n_samples,)``.

    Returns
    -------
    np.ndarray
        Rescaled logits. Shape ``(n_samples,)``.
    """
    labels = np.asarray(labels, dtype=int)

    if logits.ndim == 1 or logits.shape[1] == 1:
        p_pos = 1 / (1 + np.exp(-logits.ravel()))
        predictions = np.stack([1 - p_pos, p_pos], axis=1)
    else:
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        predictions = np.exp(shifted)
        predictions = predictions / np.sum(predictions, axis=1, keepdims=True)

    n = predictions.shape[0]
    predictions = predictions.copy()
    y_true = predictions[np.arange(n), labels]
    predictions[np.arange(n), labels] = 0
    y_wrong = np.sum(predictions, axis=1)

    return np.log(y_true + EPSILON) - np.log(y_wrong + EPSILON)


def estimate_gaussian_shadow_distribution(
    shadow_scores: np.ndarray,
    mask: np.ndarray | None,
    lira_fix_var_threshold: int = 64,
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate per-sample Gaussian parameters from shadow model scores.

    Parameters
    ----------
    shadow_scores : np.ndarray
        Rescaled logits from shadow models. Shape ``(n_shadow, n_samples)``.
    mask : np.ndarray or None
        Boolean mask selecting which shadow models contribute per sample.
        Shape ``(n_shadow, n_samples)``. If None, all models are used
        (OUT-only / non-transductive case).
    lira_fix_var_threshold : int, default=64
        Below this number of shadow models, variance is pooled across all
        samples instead of computed per-sample (see LiRA paper).

    Returns
    -------
    mean : np.ndarray
        Per-sample mean. Shape ``(n_samples,)``.
    std : np.ndarray
        Per-sample standard deviation. Shape ``(n_samples,)``.

    Raises
    ------
    ValueError
        If any sample has zero contributing shadow models for the requested
        split.
    """
    n_shadow, n_samples = shadow_scores.shape

    if mask is None:
        mean = np.mean(shadow_scores, axis=0)
        if n_shadow >= lira_fix_var_threshold:
            std = np.std(shadow_scores, axis=0)
        else:
            std = np.full(n_samples, np.std(shadow_scores))
        return mean, std

    count = np.sum(mask, axis=0)
    if np.any(count == 0):
        raise ValueError(
            "Invalid shadow membership mask: at least one sample has zero contributing shadow models "
            "for the requested split (IN/OUT), cannot estimate gaussian distribution."
        )
    mean_score = np.sum(shadow_scores * mask, axis=0) / count

    if n_shadow >= lira_fix_var_threshold:
        var_score = np.sum(((shadow_scores - mean_score) ** 2) * mask, axis=0) / count
        std_score = np.sqrt(var_score)
    else:
        residuals = (shadow_scores - mean_score) * mask
        var_score = np.sum(residuals**2) / np.sum(mask)
        std_score = np.full(n_samples, np.sqrt(var_score))

    return mean_score, std_score


class GaussianCalibration:
    r"""LiRA-style Gaussian calibration strategy.

    Parameters
    ----------
    online : bool, default=False
        If True, requires both IN and OUT shadow models per sample and scores
        with the log-likelihood ratio
        :math:`\log P(\phi\mid\mathcal{N}_{in}) - \log P(\phi\mid\mathcal{N}_{out})`.
        If False, scores with the offline 1-sided test
        :math:`-\log\,\mathrm{CDF}_{\mathcal{N}_{out}}(\phi_{target})`.

    See Also
    --------
    :class:`paname.extraction_techniques.mia.calibrated_likelihood_mia.CalibratedLikelihoodMIA`
        The orchestrator that drives this strategy.
    """

    requires_calibration_signals: bool = False

    def __init__(self, online: bool = False):
        self.online = online

    def signal_transform(self, logits: np.ndarray, labels: np.ndarray) -> np.ndarray:
        return rescale_logits(logits, labels)

    def fit(
        self,
        target_signal: np.ndarray | None,
        shadow_signals: np.ndarray | None,
        out_mask: np.ndarray | None,
    ) -> GaussianCalibrationState:
        return GaussianCalibrationState()

    def score(
        self,
        target_signal: np.ndarray,
        shadow_signals: np.ndarray,
        out_mask: np.ndarray | None,
        state: CalibrationState,
    ) -> MIAScore:
        if self.online and out_mask is not None:
            mean_in, std_in = estimate_gaussian_shadow_distribution(shadow_signals, mask=~out_mask)
            mean_out, std_out = estimate_gaussian_shadow_distribution(shadow_signals, mask=out_mask)
            pr_in = norm.logpdf(target_signal, mean_in, std_in + EPSILON)
            pr_out = norm.logpdf(target_signal, mean_out, std_out + EPSILON)
        else:
            mean_out, std_out = estimate_gaussian_shadow_distribution(shadow_signals, mask=out_mask)
            pr_in = 0.0
            pr_out = -norm.logcdf(target_signal, mean_out, std_out + EPSILON)

        return pr_in - pr_out

    def fit_and_score(
        self,
        target_signal: np.ndarray,
        shadow_signals: np.ndarray,
        out_mask: np.ndarray | None,
    ) -> tuple[GaussianCalibrationState, MIAScore]:
        state = GaussianCalibrationState()
        return state, self.score(target_signal, shadow_signals, out_mask, state)
