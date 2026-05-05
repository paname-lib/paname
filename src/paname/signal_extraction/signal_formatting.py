# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

import numpy as np

from paname.config import EPSILON


## ---------------------------------------------------------
## Shadow Model MIA helpers
## ---------------------------------------------------------


def format_shadow_signals(signals: np.ndarray) -> np.ndarray:
    """Flatten shadow pool signals for attack models (binary classifiers).

    Parameters
    ----------
    signals : np.ndarray
        Shadow model signals. Shape: ``(n_models, n_samples, *features)``.

    Returns
    -------
    np.ndarray
        Flattened signals. Shape: ``(n_models * n_samples, features_flat)``.
    """
    n_models, n_samples = signals.shape[0], signals.shape[1]
    return signals.reshape(n_models * n_samples, -1)


def format_target_signals(signals: np.ndarray) -> np.ndarray:
    """Flatten target batch signals.

    Parameters
    ----------
    signals : np.ndarray
        Target model signals. Shape: ``(batch_size, *features)``.

    Returns
    -------
    np.ndarray
        Flattened signals. Shape: ``(batch_size, features_flat)``.
    """
    batch_size = signals.shape[0]
    return signals.reshape(batch_size, -1)


## ---------------------------------------------------------
## LiRA helpers
## ---------------------------------------------------------


def rescale_logits(logits: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Rescale logits to ``log(p_true) - log(p_wrong)``.

    Converts raw logits into a scalar signal per sample that measures how much
    the model favours the true class over all other classes.

    Parameters
    ----------
    logits : np.ndarray
        Raw model logits. Shape: ``(n_samples, n_classes)`` or
        ``(n_samples, 1)`` for binary classification.
    labels : np.ndarray
        True class indices. Shape: ``(n_samples,)``.

    Returns
    -------
    np.ndarray
        Rescaled logits. Shape: ``(n_samples,)``.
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
    shadow_scores: np.ndarray, mask: np.ndarray | None, lira_fix_var_threshold: int = 64
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate per-sample Gaussian parameters from shadow model scores.

    Parameters
    ----------
    shadow_scores : np.ndarray
        Rescaled logits from shadow models. Shape: ``(n_shadow, n_samples)``.
    mask : np.ndarray or None
        Boolean mask selecting which shadow models contribute per sample.
        Shape: ``(n_shadow, n_samples)``. If None, all models are used
        (OUT-only / non-transductive case).
    lira_fix_var_threshold : int, default=64
        Below this number of shadow models, variance is computed globally
        (pooled across all samples) instead of per-sample, because low shadow
        count makes per-sample variance unreliable. See LiRA paper for details.

    Returns
    -------
    mean : np.ndarray
        Per-sample mean. Shape: ``(n_samples,)``.
    std : np.ndarray
        Per-sample standard deviation. Shape: ``(n_samples,)``.

    Raises
    ------
    ValueError
        If any sample has zero contributing shadow models for the requested
        split (IN/OUT).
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


## ---------------------------------------------------------
## RMIA helpers
## ---------------------------------------------------------


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Numerically stable softmax with temperature scaling.

    Parameters
    ----------
    logits : np.ndarray
        Raw logits. Shape: ``(n_samples, n_classes)``.
    temperature : float, default=1.0
        Temperature parameter. Higher values produce softer distributions.

    Returns
    -------
    np.ndarray
        Probability distributions. Shape: ``(n_samples, n_classes)``.
    """
    scaled = logits / temperature
    shift = scaled - np.max(scaled, axis=1, keepdims=True)
    exps = np.exp(shift)
    return exps / np.sum(exps, axis=1, keepdims=True)


def get_confidences(logits: np.ndarray, labels: np.ndarray, temperature: float = 1.0) -> np.ndarray:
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
    probs = softmax(logits, temperature)
    n = probs.shape[0]
    return probs[np.arange(n), labels.astype(int)]


def compute_expected_prob(probs: np.ndarray, mask: np.ndarray | None) -> np.ndarray:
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
