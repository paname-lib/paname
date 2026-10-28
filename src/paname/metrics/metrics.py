# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Performance metric implementations."""

from collections.abc import Iterable
from typing import cast

import numpy as np
from scipy.stats import mannwhitneyu, norm
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.utils import check_random_state


def average_precision(
    labels: Iterable[bool],
    predictions: Iterable[float],
    n_bootstrap: int = 1000,
    eps: float = 1e-10,
    random_state: int | np.random.RandomState | None = None,
) -> tuple[float, float, float]:
    """Computes the average precision for the given labels and scores.
    This function acts as a wrapper for the scikit-learn implementation.

    Parameters
    ----------
    labels : array-like of shape (n_samples,), dtype=bool
        Binary label of each sample (``True`` corresponds to the positive class).
    predictions : array-like of shape (n_samples,), dtype=floating
        Predicted score of each sample (a higher score means a higher likelihood
        of belonging to the positive class).
    n_bootstrap : int, default=1000
        Number of bootstrap replications to compute when estimating the standard error.
    eps : float, default=1e-10
        Small offset added to the standard error to avoid dividing by zero when computing the Z-statistic.
    random_state : int or np.random.RandomState, default=None
        Random state used to generate the bootstrap samples.

    Returns
    -------
    average_precision_score : float
        Average precision for the given labels and scores.
    average_precision_std_error : float
        Bootstrap standard error of the average precision.
    average_precision_p_value : float
        P-value of the one-sided Z-test for the average precision; the empirical probability of the positive class and
        bootstrap standard error are used as estimates for the mean and standard deviation, respectively.
    """

    labels, predictions = _check_binary_classification_inputs(labels, predictions)
    ap_score = float(average_precision_score(labels, predictions))

    # Compute the standard error
    rnd = check_random_state(random_state)
    bootstrap_scores = []
    for _i in range(n_bootstrap):
        idx = _make_bootstrap_sample(labels, rnd)
        ap_score_i = average_precision_score(labels[idx], predictions[idx])
        bootstrap_scores.append(ap_score_i)
    ap_std_error = float(np.std(bootstrap_scores, ddof=1))

    # Compute the p-value of the one-sided Z-test
    z_statistic = (ap_score - labels.mean()) / (ap_std_error + eps)
    ap_p_value = float(norm.cdf(-z_statistic))

    return ap_score, ap_std_error, ap_p_value


def roc_auc(labels: Iterable[bool], predictions: Iterable[float]) -> tuple[float, float, float]:
    """Computes the area under the ROC curve (AUC) for the given labels
    and scores.
    This function acts as a wrapper for the scikit-learn implementation.

    Parameters
    ----------
    labels : array-like of shape (n_samples,), dtype=bool
        Binary label of each sample (``True`` corresponds to the positive class).
    predictions : array-like of shape (n_samples,), dtype=floating
        Predicted score of each sample (a higher score means a higher likelihood
        of belonging to the positive class).

    Returns
    -------
    roc_auc_score : float
        Area under the ROC curve for the given labels and scores.
    roc_auc_std_error : float
        Standard error of the AUC, estimated using the asymptotic method of Hanley and McNeil.
    roc_auc_p_value : float
        P-value of the Mann-Whitney U-test for the scores of positive and negative samples.

    .. note::
        **Reference:**
        Hanley, J. A., McNeil, B. J. (1982).
        *The meaning and use of the area under a receiver operating characteristic (ROC) curve*.
        `Radiology 148(3) <https://pubs.rsna.org/doi/10.1148/radiology.148.3.6878708>`_
    """

    labels, predictions = _check_binary_classification_inputs(labels, predictions)
    auc_score = float(roc_auc_score(labels, predictions))

    # Compute the standard error
    n_pos = labels.sum()
    n_neg = len(labels) - n_pos
    q_1 = auc_score / (2 - auc_score)
    q_2 = 2 * auc_score**2 / (1 + auc_score)
    auc_std_error = np.sqrt(
        (auc_score * (1 - auc_score) + (n_pos - 1) * (q_1 - auc_score**2) + (n_neg - 1) * (q_2 - auc_score**2))
        / (n_pos * n_neg)
    )

    # Compute the Mann-Whitney p-value
    _, auc_p_value = cast(
        tuple[float, float], mannwhitneyu(predictions[labels == 0], predictions[labels == 1], alternative="less")
    )
    return auc_score, float(auc_std_error), float(auc_p_value)


def tpr_at_fpr(
    labels: Iterable[bool],
    predictions: Iterable[float],
    fpr: float = 1e-4,
    n_bootstrap: int = 1000,
    eps: float = 1e-10,
    random_state: int | np.random.RandomState | None = None,
) -> tuple[float, float, float]:
    """Computes the true positive rate at the given false positive rate for
    the given labels and scores.
    The decision threshold that ensures the desired FPR is first computed.
    Then the TPR at this decision threshold is returned.

    Parameters
    ----------
    labels : array-like of shape (n_samples,), dtype=bool
        Binary label of each sample (``True`` corresponds to the positive class).
    predictions : array-like of shape (n_samples,), dtype=floating
        Predicted score of each sample (a higher score means a higher likelihood
        of belonging to the positive class).
    fpr : float, default=1e-4
        Target false positive rate.
    n_bootstrap : int, default=1000
        Number of bootstrap replications to compute when estimating the standard error.
    eps : float, default=1e-10
        Small offset added to the standard error to avoid dividing by zero when computing the Z-statistic.
    random_state : int or np.random.RandomState, default=None
        Random state used to generate the bootstrap samples.

    Returns
    -------
    tpr : float
        True positive rate at the given false positive rate for the given labels
        and scores.
    tpr_std_error : float
        Bootstrap standard error of the true positive rate.
    tpr_p_value : float
        P-value of the one-sided Z-test for the true positive rate; the desired FPR and the bootstrap standard error
        are used as estimates for the mean and standard deviation, respectively.
    """

    labels, predictions = _check_binary_classification_inputs(labels, predictions)
    if fpr < 0 or fpr > 1:
        raise ValueError(f"FPR should be between 0 and 1; got {fpr}")

    fprs, tprs, _thresholds = roc_curve(labels, predictions, pos_label=1)
    tpr_at_fpr = float(tprs[fprs <= fpr][-1])

    # Compute the standard error
    bootstrap_tprs = []
    rnd = check_random_state(random_state)
    for _i in range(n_bootstrap):
        idx = _make_bootstrap_sample(labels, rnd)
        fpr_i, tpr_i, _ = roc_curve(labels[idx], predictions[idx], pos_label=1)
        bootstrap_tprs.append(tpr_i[fpr_i <= fpr][-1])
    tpr_std_error = float(np.std(bootstrap_tprs, ddof=1))

    # Compute the p-value of the one-sided Z-test
    z_statistic = (tpr_at_fpr - fpr) / (tpr_std_error + eps)
    tpr_p_value = float(norm.cdf(-z_statistic))

    return tpr_at_fpr, tpr_std_error, tpr_p_value


def _check_binary_classification_inputs(
    labels: Iterable[bool], predictions: Iterable[float]
) -> tuple[np.ndarray, np.ndarray]:
    """Checks that the given labels and predictions are valid, then returns
    them as NumPy arrays.

    Parameters
    ----------
    labels : array-like of shape (n_samples,), dtype=bool
        Binary label of each sample (``True`` corresponds to the positive class).
    predictions : array-like of shape (n_samples,), dtype=floating
        Predicted score of each sample (a higher score means a higher likelihood
        of belonging to the positive class).

    Returns
    -------
    labels : ndarray of shape (n_samples,), dtype=np.int32
        Input labels represented as an ndarray with dtype ``np.int32``.
    predictions : ndarray of shape (n_samples,), dtype=np.float64
        Input scores represented as an ndarray with dtype ``np.float64``.
    """

    labels, predictions = np.array(labels).astype(int), np.array(predictions)

    # Check that inputs are valid
    if not len(labels):
        raise ValueError("len(labels) should be >= 1")
    if not len(predictions):
        raise ValueError("len(predictions) should be >= 1")
    if len(labels) != len(predictions):
        raise ValueError(f"labels and predictions have different lengths ({len(labels)} and {len(predictions)})")
    label_values = np.unique(labels).tolist()
    if len(label_values) == 1:
        raise ValueError("All elements have the same label")

    return labels, predictions


def _make_bootstrap_sample(labels: np.ndarray, random_state: np.random.RandomState) -> np.ndarray:
    """Generates a resampling index for the labels and predictions, ensuring that there are at least one positive
    sample and one negative sample in the resampled arrays.

    Parameters
    ----------
    labels : ndarray of shape (n_samples,), dtype=np.int32
        Input labels.
    random_state : np.random.RandomState
        Random state used for resampling.

    Returns
    -------
    index : ndarray of shape (n_samples,), dtype=np.int64
        Resampling index.
    """
    n_pos, n_neg = 0, 0
    n_samples = len(labels)
    idx = np.zeros(n_samples).astype(np.int64)  # added for pyright compliance only
    while n_pos == 0 or n_neg == 0:
        # Regenerate if either the positive or negative class is missing
        idx = random_state.choice(n_samples, n_samples, replace=True)
        n_pos = labels[idx].sum()
        n_neg = n_samples - n_pos
    return idx
