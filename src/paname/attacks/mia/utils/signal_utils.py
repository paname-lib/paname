# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

"""Pure-numpy signal utilities shared by LiRA, RMIA, and future shadow-model MIAs."""

from typing import Tuple

import numpy as np


# ── LiRA helpers ──────────────────────────────────────────────────────────────

# Below this number of shadow models, variance is computed on all samples instead of per-sample.
_FIX_VAR_THRESHOLD = 64


def rescale_logits(logits: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Rescale logits to log(p_true) - log(p_wrong)."""
    labels = np.asarray(labels, dtype=int)

    if logits.shape[1] == 1:
        p_pos = 1 / (1 + np.exp(-logits.ravel()))
        predictions = np.stack([1 - p_pos, p_pos], axis=1)
    else:
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        predictions = np.exp(shifted)
        predictions = predictions / np.sum(predictions, axis=1, keepdims=True)

    n = predictions.shape[0]
    y_true = predictions[np.arange(n), labels]
    predictions[np.arange(n), labels] = 0
    y_wrong = np.sum(predictions, axis=1)

    return np.log(y_true + 1e-45) - np.log(y_wrong + 1e-45)


def estimate_gaussian_shadow_distribution(
    shadow_scores: np.ndarray, mask: np.ndarray | None
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute Mean and Std of shadow scores, filtering by mask.

    If mask is None, assumes all models are used (OUT-only / non-transductive).
    """
    n_shadow, n_samples = shadow_scores.shape

    if mask is None:
        mean = np.mean(shadow_scores, axis=0)
        if n_shadow >= _FIX_VAR_THRESHOLD:
            std = np.std(shadow_scores, axis=0)
        else:
            std = np.full(n_samples, np.std(shadow_scores))
        return mean, std

    count = np.sum(mask, axis=0)
    mean_score = np.sum(shadow_scores * mask, axis=0) / count

    if n_shadow >= _FIX_VAR_THRESHOLD:
        var_score = np.sum(((shadow_scores - mean_score) ** 2) * mask, axis=0) / count
        std_score = np.sqrt(var_score)
    else:
        residuals = (shadow_scores - mean_score) * mask
        var_score = np.sum(residuals**2) / np.sum(mask)
        std_score = np.full(n_samples, np.sqrt(var_score))

    return mean_score, std_score


# ── RMIA helpers ──────────────────────────────────────────────────────────────


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Stable softmax with temperature scaling."""
    scaled = logits / temperature
    shift = scaled - np.max(scaled, axis=1, keepdims=True)
    exps = np.exp(shift)
    return exps / np.sum(exps, axis=1, keepdims=True)


def get_confidences(logits: np.ndarray, labels: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Convert logits to probabilities of the true class (Confidences)."""
    probs = softmax(logits, temperature)
    n = probs.shape[0]
    return probs[np.arange(n), labels.astype(int)]


def compute_expected_prob(probs: np.ndarray, mask: np.ndarray | None) -> np.ndarray:
    """Compute E[P(y|x)] over shadow models, optionally filtered by mask."""
    if mask is None:
        return np.mean(probs, axis=0)

    count = np.sum(mask, axis=0)
    safe_count = np.maximum(count, 1)
    return np.sum(probs * mask, axis=0) / safe_count
