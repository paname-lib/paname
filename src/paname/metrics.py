# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

# from pydantic.dataclasses import dataclass

import numpy as np
from sklearn.metrics import accuracy_score, roc_auc_score, roc_curve

from paname.io.dataset import Dataset


class Metrics:
    def __init__(self) -> None:
        pass


class MIAMetrics(Metrics):

    def __init__(
        self, membership_label: list[bool], membership_score: list[float], threshold: float | None = None
    ) -> None:
        self.membership_label = membership_label
        self.membership_score = membership_score
        self.threshold = threshold

        self._check_params()
        self._compute_metrics()

    def _check_params(self):
        if len(self.membership_label) != len(self.membership_score):
            raise ValueError("Membership label and membership score must have the same length")
        if self.threshold is not None:
            if self.threshold < 0 or self.threshold > 1:
                raise ValueError("Threshold must be between 0 and 1")

    def _compute_metrics(self) -> None:

        self.auc = roc_auc_score(self.membership_label, self.membership_score)
        fpr, tpr, _ = roc_curve(self.membership_label, self.membership_score)

        # TPR at 1% FPR
        fpr_1pct_idx = np.where(fpr >= 0.01)[0]
        if len(fpr_1pct_idx) > 0:
            self.tpr_at_1_percent_fpr = float(tpr[fpr_1pct_idx[0]])
        else:
            self.tpr_at_1_percent_fpr = 0.0

        if self.threshold is not None:
            predictions = np.array(self.membership_score) > self.threshold
            self.accuracy = accuracy_score(self.membership_label, predictions)
        else:
            self.accuracy = None

    def __str__(self) -> str:
        metrics_dict = {"auc": self.auc, "tpr@1%_fpr": self.tpr_at_1_percent_fpr}
        if self.accuracy is not None:
            metrics_dict["accuracy"] = self.accuracy
        return str(metrics_dict)

    def to_dict(self) -> dict:
        """Return metrics as dictionary."""
        return {"auc": self.auc, "tpr_at_1_percent_fpr": self.tpr_at_1_percent_fpr, "accuracy": self.accuracy}


class ReconstructionMetrics:

    def __init__(self, subset_training_sample: Dataset, reconstructed_samples: Dataset) -> None:

        self.subset_training_sample = subset_training_sample
        self.reconstructed_samples = reconstructed_samples

        self._compute_metrics(subset_training_sample, reconstructed_samples)

    def _compute_metrics(self, subset_training_sample: Dataset, reconstructed_samples: Dataset) -> None:
        """For now only perfect reconstruction"""
        self.proportion_reconstructed = np.mean([x in subset_training_sample for x in reconstructed_samples])
