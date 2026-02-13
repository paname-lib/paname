# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

from collections.abc import Iterable

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def calibrate_decision_threshold(scores_negatives: np.ndarray, fpr: float = 0.01) -> float:
    """Computes the decision threshold leading to a specific False Positive Rate (FPR)."""

    # Ensure not empty
    if not len(scores_negatives):
        raise ValueError("scores for threshold calibration should not be empty.")

    # Default quantile method uses interpolation, we set it to higher for strict fpr guarantee
    threshold = float(np.quantile(scores_negatives, q=1 - fpr, method="higher"))

    return threshold


def average_precision(labels: Iterable[bool], predictions: Iterable[float]) -> float:
    """Computes the average precision for the given labels and scores.
    This function acts as a wrapper for the scikit-learn implementation."""

    labels, predictions = _check_binary_classification_inputs(labels, predictions)
    return float(average_precision_score(labels, predictions))


def roc_auc(labels: Iterable[bool], predictions: Iterable[float]) -> float:
    """Computes the area under the ROC curve (AUC) for the given labels
    and scores.
    This function acts as a wrapper for the scikit-learn implementation."""

    labels, predictions = _check_binary_classification_inputs(labels, predictions)
    return float(roc_auc_score(labels, predictions))


def tpr_at_fpr(labels: Iterable[bool], predictions: Iterable[float], fpr: float = 1e-4) -> float:
    """Computes the true positive rate at the given false positive rate for
    the given labels and scores.
    The decision threshold that ensures the desired FPR is first computed.
    Then the TPR at this decision threshold is returned."""

    labels, predictions = _check_binary_classification_inputs(labels, predictions)
    if fpr < 0 or fpr > 1:
        raise ValueError(f"FPR should be between 0 and 1; got {fpr}")

    threshold = calibrate_decision_threshold(predictions[labels == 0], fpr=fpr)
    n_true_positives = labels[predictions >= threshold].sum()
    return n_true_positives / labels.sum()


def _check_binary_classification_inputs(
    labels: Iterable[bool], predictions: Iterable[float]
) -> tuple[np.ndarray, np.ndarray]:
    """Checks that the given labels and predictions are valid, then returns
    them as NumPy arrays."""

    labels, predictions = np.array(labels).astype(int), np.array(predictions)

    # Check that inputs are valid
    if not len(labels):
        raise ValueError("len(labels) should be >= 1")
    if not len(predictions):
        raise ValueError("len(predictions) should be >= 1")
    if len(labels) != len(predictions):
        raise ValueError("labels and predictions have different lengths " f"({len(labels)} and {len(predictions)})")
    label_values = np.unique(labels).tolist()
    if len(label_values) == 1:
        raise ValueError("All elements have the same label")

    return labels, predictions
