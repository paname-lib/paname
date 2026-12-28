# SPDX-FileCopyrightText: 2026 PANAME Consortium (ANSSI, CNIL, Inria and PEReN)
#
# SPDX-License-Identifier: MIT

"""Computation, storing, and export of performance metrics for MIAs."""

import csv
from collections.abc import Iterable, Sequence
from typing import Self

from paname.metrics.base import ExtractionTechniqueResults
from paname.metrics.metrics import roc_auc, tpr_at_fpr


# False positive rates of the TPR metrics computed by default
DEFAULT_TPR_FPRS: list[float] = [1e-2, 1e-4]


def format_tpr_fpr(fpr: float) -> str:
    """Formats a false positive rate as the percentage written in the metric name
    (e.g. ``1`` for 1%, ``0.01`` for 0.01%)."""
    return f"{fpr * 100:.10f}".rstrip("0").rstrip(".")


def build_mia_metrics(tpr_fprs: Sequence[float] | None = None) -> dict:
    """Builds the MIA metrics: the AUC and the TPR at each given false positive rate.

    Parameters
    ----------
    tpr_fprs : sequence of floats, default=None
        False positive rates at which the TPR is computed; one ``"TPR@{fpr}%"`` metric per value.
        If set to ``None``, ``DEFAULT_TPR_FPRS`` is used.

    Returns
    -------
    metrics : dict
        Metric name -> callable, as expected by :class:`MIAResult`.

    Raises
    ------
    ValueError
        If a false positive rate is not strictly between 0 and 1, or if two values give the same
        metric name.
    """
    if tpr_fprs is None:
        tpr_fprs = DEFAULT_TPR_FPRS
    fprs = [float(fpr) for fpr in tpr_fprs]
    for fpr in fprs:
        if not 0 < fpr < 1:
            raise ValueError(f"Each TPR false positive rate should be strictly between 0 and 1; got {fpr}")
    names = [f"TPR@{format_tpr_fpr(fpr)}%" for fpr in fprs]
    if len(set(names)) != len(names):
        raise ValueError(f"The TPR false positive rates should give distinct metric names; got {names}")
    metrics: dict = {"AUC": roc_auc}
    for name, fpr in zip(names, fprs, strict=True):
        metrics[name] = lambda labels, predictions, fpr=fpr: tpr_at_fpr(labels, predictions, fpr=fpr, random_state=0)
    return metrics


DEFAULT_METRICS = build_mia_metrics()


class MIAResult(ExtractionTechniqueResults):
    """Handles the computation, storing, and export of MIA results and
    performance metrics for MIAs.

    Parameters
    ----------
    membership : array-like of shape (n_samples,), dtype=bool
        Membership labels of the target samples (``True`` means that the sample
        is a member of the training set).
    mia_scores : array-like of shape (n_samples,), dtype=floating
        Membership scores of the target samples (a higher score means a higher
        likelihood of being a member of the training set).
    metrics : dict, default=None
        Performance metrics to compute.
        Keys are strings containing the names of the metrics; the corresponding
        values are callables implementing the metrics.
        Each callable must take two arguments: the membership labels
        (``membership``) and the membership scores (``mia_scores``).
        If set to ``None``, the default metrics are used: the AUC and the TPR at each FPR of
        ``tpr_fprs`` (see :func:`build_mia_metrics`).

        Note: a TPR at a given FPR is only measurable if ``membership`` contains at least 1 / FPR
        non-members; otherwise its value, standard error and p-value are ``nan`` and a warning is
        emitted (see :func:`~paname.metrics.metrics.tpr_at_fpr`).
    tpr_fprs : sequence of floats, default=None
        False positive rates at which the TPR metrics are computed when ``metrics`` is set to
        ``None`` (one ``"TPR@{fpr}%"`` metric per value, plus the AUC). If set to ``None``,
        ``DEFAULT_TPR_FPRS`` is used.

    Raises
    ------
    ValueError
        If both ``metrics`` and ``tpr_fprs`` are provided, or if a FPR of ``tpr_fprs`` is invalid
        (see :func:`build_mia_metrics`).

    Attributes
    ----------
    metrics : dict
        Performance metrics, stored as a metric_name -> metric_value map.
    standard_errors : dict
        Standard errors of the performance metrics, stored as a metric_name -> metric_standard_error map.
    p_values : dict
        P-values for the performance metrics, stored as a metric_name -> metric_p_value map.
    results : dict
        Raw MIA results.
    """

    def __init__(
        self: Self,
        membership: Iterable[bool],
        mia_scores: Iterable[float],
        metrics: dict | None = None,
        tpr_fprs: Sequence[float] | None = None,
    ):
        super().__init__()
        if metrics is not None and tpr_fprs is not None:
            raise ValueError("Provide either the 'metrics' dictionary or 'tpr_fprs', not both.")
        if metrics is None:
            metrics = build_mia_metrics(tpr_fprs)
        membership = list(membership)
        mia_scores = list(mia_scores)
        self.results = {"mia_scores": mia_scores, "membership": membership}
        metrics_tuples = {name: metric(membership, mia_scores) for name, metric in metrics.items()}
        self.metrics = {name: value for name, (value, _, _) in metrics_tuples.items()}
        self.standard_errors = {name: std_error for name, (_, std_error, _) in metrics_tuples.items()}
        self.p_values = {name: p_value for name, (_, _, p_value) in metrics_tuples.items()}

    def _json_preprocessed_results(self: Self) -> dict:
        """Returns the raw results as a JSON-serializable dictionary.

        NumPy scalar values (e.g. ``numpy.float32``/``numpy.float64`` scores or ``numpy.bool_``
        labels) are converted to native Python scalars so that the returned dictionary can be
        serialized by ``json.dumps``.

        Returns
        -------
        json_preprocessed_results : dict
            Raw MIA results represented using JSON-serializable types.
        """

        return {
            "mia_scores": [float(score) for score in self.results["mia_scores"]],
            "membership": [bool(label) for label in self.results["membership"]],
        }

    def _write_results_to_csv(self: Self, file_path: str = "results.csv"):
        """Writes the raw results to a CSV-formatted file.

        Parameters
        ----------
        file_path : str, default=``"results.csv"``
            Path to the output file.
        """

        with open(file_path, "w", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=["MIA score", "Membership"])
            writer.writeheader()
            for score, label in zip(self.results["mia_scores"], self.results["membership"], strict=True):
                writer.writerow({"MIA score": score, "Membership": label})
