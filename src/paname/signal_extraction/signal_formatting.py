# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

import numpy as np


EPSILON = 1e-45


def format_shadow_signals(signals: np.ndarray) -> np.ndarray:
    """
    Default formatting for shadow pool signals, when using attack models (binary classifiers).
    Flatten (n_models, n_samples, *features) to 2D (n_models * n_samples, features_flat).
    """
    n_models, n_samples = signals.shape[0], signals.shape[1]
    return signals.reshape(n_models * n_samples, -1)


def format_target_signals(signals: np.ndarray) -> np.ndarray:
    """
    Default formatting for target batch signals.
    Flatten (batch_size, *features) to 2D (batch_size, features_flat).
    """
    batch_size = signals.shape[0]
    return signals.reshape(batch_size, -1)


##### LiRA helpers ####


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

    return np.log(y_true + EPSILON) - np.log(y_wrong + EPSILON)


def estimate_gaussian_shadow_distribution(
    shadow_scores: np.ndarray, mask: np.ndarray | None, lira_fix_var_threshold: int = 64
) -> tuple[np.ndarray, np.ndarray]:
    """Compute Mean and Std of shadow scores, filtering by mask.

    If mask is None, assumes all models are used (OUT-only / non-transductive).

    Below this number of shadow models, variance is computed on all samples instead of per-sample.
    low shadow count makes per-sample variance unreliable. See LiRA paper for details.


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
