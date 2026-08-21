# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Computation, storing, and export of performance metrics for MIAs."""

import csv
from collections.abc import Iterable
from typing import Self

import numpy as np

from paname.metrics.base import ExtractionTechniqueResults
from paname.metrics.metrics import roc_auc, tpr_at_fpr


DEFAULT_METRICS = {
    "AUC": roc_auc,
    "TPR@1%": lambda labels, predictions: tpr_at_fpr(labels, predictions, fpr=1e-2),
    "TPR@0.01%": lambda labels, predictions: tpr_at_fpr(labels, predictions, fpr=1e-4),
}

DESCRIBE_METRICS = {
    "AUC": "Illustrates the performance of the classifier : formally, it is the area under the TPR@FPR curve for "
    "different values of FPR. Probabilistically, one can interpret that as the probability, given a "
    "{member, non-member} pair, that the mia score of the member is higher than the mia score of the non-member",
    "TPR@1%": "Fraction of members that are classified as such when choosing an operating point"
    " where only 1% of actual non-members are classified as members",
    "TPR@0.01%": "Fraction of members that are classified as such when choosing an operating point"
    " where only 0.01% of actual non-members are classified as members",
}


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
        If set to ``None``, the default metrics stored in the global variable
        ``DEFAULT_METRICS`` are used.

    Attributes
    ----------
    metrics : dict
        Performance metrics, stored as a metric_name -> metric_value map.
    results : dict
        Raw MIA results.
    """

    def __init__(
        self: Self,
        membership: Iterable[bool],
        mia_scores: Iterable[float],
        metrics: dict | None = None,
        max_metric_samples: int = 1_000_000,
        metric_seed: int = 0,
    ):
        super().__init__()
        if metrics is None:
            metrics = DEFAULT_METRICS
        # Keep scores and labels as contiguous NumPy arrays (never Python lists)
        # so memory stays bounded for large audit datasets. The membership dtype
        # is preserved (int or bool) to keep exports and downstream behavior
        # consistent with the provided labels.
        self._scores = np.asarray(mia_scores)
        self._membership = np.asarray(membership)
        self.results = {"mia_scores": self._scores, "membership": self._membership}
        # Compute each metric on the full data, subsampling when the dataset is
        # too large for in-memory metric computation.
        self.metrics = {
            name: self._compute_metric(metric, max_metric_samples, metric_seed) for name, metric in metrics.items()
        }

    def _compute_metric(self, metric, max_metric_samples: int, seed: int):
        """Evaluate ``metric`` on the stored labels and scores.

        When the number of samples exceeds ``max_metric_samples``, a fixed random
        subsample (determined by ``seed``) is used so that metrics relying on
        in-memory sorting (e.g. scikit-learn ROC) remain tractable for very
        large audit datasets.
        """
        n = self._scores.shape[0]
        if n > max_metric_samples:
            rng = np.random.default_rng(seed)
            idx = rng.choice(n, size=max_metric_samples, replace=False)
            return metric(self._membership[idx], self._scores[idx])
        return metric(self._membership, self._scores)

    def _json_preprocessed_results(self: Self) -> dict:
        """Returns the raw results as a JSON-serializable dictionary.

        Returns
        -------
        json_preprocessed_results : dict
            Raw MIA results represented using JSON-serializable types.
        """

        # Convert the stored arrays to JSON-serializable lists on demand, so the
        # full list is only materialized when a full JSON export is requested.
        return {
            "mia_scores": self._scores.tolist(),
            "membership": self._membership.tolist(),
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
