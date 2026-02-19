# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT


from typing import Tuple

import numpy as np


##### LiRA helpers ####


# Below this number of shadow models, variance is computed on all samples instead of per-sample.
# low shadow count makes per-sample variance unreliable. See LiRA paper for details.
_LiRA_FIX_VAR_THRESHOLD = 64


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
        if n_shadow >= _LiRA_FIX_VAR_THRESHOLD:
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

    if n_shadow >= _LiRA_FIX_VAR_THRESHOLD:
        var_score = np.sum(((shadow_scores - mean_score) ** 2) * mask, axis=0) / count
        std_score = np.sqrt(var_score)
    else:
        residuals = (shadow_scores - mean_score) * mask
        var_score = np.sum(residuals**2) / np.sum(mask)
        std_score = np.full(n_samples, np.sqrt(var_score))

    return mean_score, std_score
