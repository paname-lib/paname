# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Performance metric implementations."""

import logging
import math
from collections.abc import Iterable
from typing import cast

import numpy as np
from scipy.stats import mannwhitneyu, norm
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.utils import check_random_state


logger = logging.getLogger(__name__)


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
        Target false positive rate, strictly between 0 and 1.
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

    Raises
    ------
    ValueError
        If ``fpr`` is not strictly between 0 and 1, or if ``labels`` and ``predictions`` are invalid.

    Notes
    -----
    With ``n`` non-members, the FPR can only take the values ``0, 1/n, 2/n, ...``:

    - if ``fpr`` is lower than ``1/n``, the TPR at this FPR is not measurable (the value that would be
      returned is the TPR at FPR = 0, i.e. the fraction of members scored above the highest non-member):
      ``(nan, nan, nan)`` is returned and a warning is emitted;
    - if ``fpr`` is lower than ``10/n``, the estimate is imprecise: a warning is emitted but the value
      is still returned.
    """

    labels, predictions = _check_binary_classification_inputs(labels, predictions)
    if math.isnan(fpr) or fpr <= 0 or fpr >= 1:
        raise ValueError(f"FPR should be strictly between 0 and 1; got {fpr}")

    # With n non-members, the FPR can only take the values 0, 1/n, 2/n, ...
    n_non_members = int((labels == 0).sum())
    if fpr < 1.0 / n_non_members:
        logger.warning(
            "TPR at FPR=%g is not measurable with %d non-members: the FPR can only take the values 0, 1/%d, "
            "2/%d, ..., so the value that would be returned is the TPR at FPR = 0, i.e. the fraction of members "
            "scored above the highest non-member: it is very noisy and strongly overestimated. Returning NaN. "
            "To report TPR at FPR=%g, evaluate on a dataset with at least %d non-members (%d recommended for "
            "a reliable estimate).",
            fpr,
            n_non_members,
            n_non_members,
            n_non_members,
            fpr,
            math.ceil(1 / fpr),
            math.ceil(10 / fpr),
        )
        nan = float("nan")
        return nan, nan, nan
    if fpr < 10.0 / n_non_members:
        logger.warning(
            "TPR at FPR=%g is estimated with %d non-members, fewer than the recommended 10 / FPR = %d: the "
            "estimate is imprecise, and its standard error does not reflect the uncertainty of the decision "
            "threshold.",
            fpr,
            n_non_members,
            math.ceil(10 / fpr),
        )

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


def reconstruction_precision(
    success: Iterable[bool], scores: Iterable[float] | None = None, tau: float | None = None
) -> float:
    """Computes the precision of a reconstruction attack, i.e. the fraction of reconstructed samples
    (with a score greater than or equal to ``tau``) that successfully reconstruct a target sample.

    ``success`` and ``scores`` are independent: ``scores`` are the attack's own confidence, computed
    without access to the target samples, and select which reconstructed samples are kept (denominator);
    ``success`` is the ground truth, obtained by comparing each reconstructed sample to the target samples
    (typically ``dist <= delta``), and tells which kept samples are genuine reconstructions (numerator).

    Parameters
    ----------
    success : array-like of shape (n_reconstructed,), dtype=bool
        Whether each reconstructed sample successfully reconstructs at least one target sample, according
        to the matching decision (e.g. its distance to a target sample is lower than or equal to a
        threshold ``delta``). It does not depend on ``scores``.
    scores : array-like of shape (n_reconstructed,), dtype=floating, default=None
        Score of each reconstructed sample (a higher score means a higher confidence of the attack).
        Only required if ``tau`` is given.
    tau : float, default=None
        Score threshold: only reconstructed samples with a score >= ``tau`` are kept.
        If set to ``None``, all reconstructed samples are kept.

    Returns
    -------
    precision : float
        Precision of the reconstruction attack, ``nan`` if no reconstructed sample is kept.
    """

    if tau is not None and scores is None:
        raise ValueError("scores are required to apply a score threshold tau")
    inputs = _check_reconstruction_inputs({"success": success, "scores": scores})
    success = inputs["success"]
    if tau is not None:
        success = success[inputs["scores"] >= tau]
    return float(success.mean()) if len(success) else float("nan")


def reconstruction_count(target_best_scores: Iterable[float], tau: float | None = None) -> int:
    """Computes the count of a reconstruction attack, i.e. the number of distinct target samples
    successfully reconstructed by at least one reconstructed sample (with a score greater than or
    equal to ``tau``).

    Parameters
    ----------
    target_best_scores : array-like of shape (n_targets,), dtype=floating
        For each target sample, highest score among the reconstructed samples successfully
        reconstructing it (according to the matching decision, e.g. distance lower than or equal to
        ``delta``), ``-inf`` if there is none. A target sample is then counted at ``tau`` if and only if
        this score is >= ``tau``.
    tau : float, default=None
        Score threshold: only reconstructed samples with a score >= ``tau`` are kept.
        If set to ``None``, all reconstructed samples are kept.

    Returns
    -------
    count : int
        Number of successfully reconstructed target samples.
    """

    target_best_scores = _check_reconstruction_inputs({}, {"target_best_scores": target_best_scores})[
        "target_best_scores"
    ]
    matched = target_best_scores > -np.inf
    if tau is not None:
        matched &= target_best_scores >= tau
    return int(matched.sum())


def precision_count_curve(
    success: Iterable[bool], scores: Iterable[float], target_best_scores: Iterable[float]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Computes the precision and count of a reconstruction attack for every score threshold.
    See :func:`reconstruction_precision` and :func:`reconstruction_count`.

    Parameters
    ----------
    success : array-like of shape (n_reconstructed,), dtype=bool
        Whether each reconstructed sample successfully reconstructs at least one target sample, according
        to the matching decision (e.g. distance lower than or equal to ``delta``). It does not depend on
        ``scores``: see :func:`reconstruction_precision`.
    scores : array-like of shape (n_reconstructed,), dtype=floating
        Score of each reconstructed sample (a higher score means a higher confidence of the attack).
    target_best_scores : array-like of shape (n_targets,), dtype=floating
        For each target sample, highest score among the reconstructed samples successfully
        reconstructing it, ``-inf`` if there is none.

    Returns
    -------
    precisions : ndarray of shape (n_thresholds,), dtype=np.float64
        Precision for each score threshold.
    counts : ndarray of shape (n_thresholds,), dtype=np.int64
        Count for each score threshold.
    thresholds : ndarray of shape (n_thresholds,), dtype=np.float64
        Distinct scores of the reconstructed samples, in decreasing order.
    """

    inputs = _check_reconstruction_inputs(
        {"success": success, "scores": scores}, {"target_best_scores": target_best_scores}
    )
    success, scores = inputs["success"], inputs["scores"]
    if not len(scores):
        return np.array([], dtype=float), np.array([], dtype=int), np.array([], dtype=float)

    order = np.argsort(-scores, kind="stable")
    cumulative_success = np.cumsum(success[order])
    # Index of the last reconstructed sample with each distinct score, in decreasing order of scores
    negated_thresholds, first_index = np.unique(-scores[order], return_index=True)
    last_index = np.append(first_index[1:], len(scores)) - 1
    thresholds = -negated_thresholds

    best_scores = inputs["target_best_scores"]
    best_scores = np.sort(best_scores[best_scores > -np.inf])
    counts = len(best_scores) - np.searchsorted(best_scores, thresholds, side="left")
    return cumulative_success[last_index] / (last_index + 1), counts, thresholds


def precision_count_delta_curve(
    min_distances: Iterable[float], target_min_distances: Iterable[float], deltas: Iterable[float] | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Computes the precision and count of a reconstruction attack for every distance threshold ``delta``,
    at fixed score threshold (i.e. for a fixed set of kept reconstructed samples).

    A reconstructed sample successfully reconstructs a target sample at ``delta`` if their distance is lower
    than or equal to ``delta``. See :func:`reconstruction_precision` and :func:`reconstruction_count`.

    Parameters
    ----------
    min_distances : array-like of shape (n_reconstructed,), dtype=floating
        For each kept reconstructed sample, distance to its closest eligible target sample
        (``inf`` if there is none).
    target_min_distances : array-like of shape (n_targets,), dtype=floating
        For each target sample, distance to its closest kept reconstructed sample (``inf`` if there is none).
    deltas : array-like of floats, default=None
        Distance thresholds at which precision and count are computed.
        If set to ``None``, every distinct finite distance of ``min_distances`` and ``target_min_distances``
        is used, i.e. every distance threshold at which precision or count changes.

    Returns
    -------
    precisions : ndarray of shape (n_thresholds,), dtype=np.float64
        Precision for each distance threshold, ``nan`` if no reconstructed sample is kept.
    counts : ndarray of shape (n_thresholds,), dtype=np.int64
        Count for each distance threshold.
    deltas : ndarray of shape (n_thresholds,), dtype=np.float64
        Distance thresholds, in increasing order.
    """

    inputs = _check_reconstruction_inputs(
        {"min_distances": min_distances}, {"target_min_distances": target_min_distances}
    )
    min_distances = np.sort(inputs["min_distances"])
    target_min_distances = np.sort(inputs["target_min_distances"])
    if deltas is None:
        deltas = np.concatenate([min_distances, target_min_distances])
        deltas = deltas[np.isfinite(deltas)]
    deltas = np.unique(np.asarray(list(deltas), dtype=float))

    # Number of distances lower than or equal to each delta
    n_successes = np.searchsorted(min_distances, deltas, side="right")
    counts = np.searchsorted(target_min_distances, deltas, side="right")
    precisions = n_successes / len(min_distances) if len(min_distances) else np.full(len(deltas), np.nan)
    return precisions, counts, deltas


def _check_reconstruction_inputs(
    candidate_inputs: dict[str, Iterable | None], target_inputs: dict[str, Iterable | None] | None = None
) -> dict[str, np.ndarray]:
    """Checks that the inputs of reconstruction metrics are valid, then returns them as NumPy arrays.

    Unlike :func:`_check_binary_classification_inputs`, empty inputs are allowed: an attack may filter out all
    its reconstructed samples, and metrics are then ``nan`` (precision) or 0 (count).

    Parameters
    ----------
    candidate_inputs : dict[str, array-like or None]
        Inputs with one value per reconstructed sample, by name (``None`` inputs are ignored). The input named
        ``"success"`` holds booleans, the others floats.
    target_inputs : dict[str, array-like or None], default=None
        Inputs with one float value per target sample, by name (``None`` inputs are ignored).

    Returns
    -------
    inputs : dict[str, np.ndarray]
        The non-``None`` inputs, as ndarrays (dtype ``bool`` for ``"success"``, ``np.float64`` otherwise).

    Raises
    ------
    ValueError
        If the inputs with one value per reconstructed sample have different lengths, or if float inputs contain
        ``nan``.
    """

    inputs = {}
    for name, values in (candidate_inputs | (target_inputs or {})).items():
        if values is None:
            continue
        inputs[name] = np.asarray(values, dtype=bool if name == "success" else float).reshape(-1)
        if name != "success" and np.isnan(inputs[name]).any():
            raise ValueError(f"{name} should not contain nan")
    lengths = {name: len(inputs[name]) for name in candidate_inputs if name in inputs}
    if len(set(lengths.values())) > 1:
        described = " and ".join(f"{name} ({length})" for name, length in lengths.items())
        raise ValueError(f"Inputs have different lengths: {described}")
    return inputs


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
