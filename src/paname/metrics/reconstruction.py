# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

"""Computation, storing, and export of performance metrics for MIAs."""

import csv
from collections.abc import Iterable, Callable
from typing import Self, Generic, TypeVar
import numpy as np
from paname.io.dataset import DataloaderBuilder, MIADataset

from paname.metrics.base import ExtractionTechniqueResults
from paname.metrics.metrics import roc_auc, tpr_at_fpr

BatchT = TypeVar("BatchT", covariant=True)


DEFAULT_METRICS = {
    "AUC": roc_auc,
    "TPR@1%": lambda labels, predictions: tpr_at_fpr(labels, predictions, fpr=1e-2),
    "TPR@0.01%": lambda labels, predictions: tpr_at_fpr(labels, predictions, fpr=1e-4),
}


class ReconstructionResult(ExtractionTechniqueResults, Generic[BatchT]):
    """Handles the computation, storing, and export of MIA results and
    performance metrics for Reconstruction attacks.

    # TODO: ground truth do no need to contain non members, it could not be a MIA DATASET. Simiarly, the reconstructed dataset does not need a membership column (assumed at 0) and could be a simple arrow dataset.
    
    Parameters
    ----------
    ground_truth_dataset : MIADataset, typically the training dataset
        Required to compute decision member/non-member for candidate reconstructed samples.
    reconstructed_dataset : MIADataset of reconstructed samples
    scores : array-like of shape (n_samples,), dtype=floating
        Scores of the reconstructed samples .
    distance_fn : Callable[[float, float], float]
        Function to compute the distance between reconstructed samples and training samples.
    threshold : float
        Distance threshold to decide whether a reconstructed sample is considered a member of the training set.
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
    membership : list[bool]
        Membership labels of the reconstructed samples (``True`` means that the sample is considered a member of the training set based on the distance threshold).
    metrics : dict
        Performance metrics, stored as a metric_name -> metric_value map.
    results : dict
        Raw reconstruction results.
    """

    def __init__(
        self: Self,
        ground_truth_dataset: MIADataset,
        reconstructed_dataset: MIADataset,
        dataloader_builder: DataloaderBuilder[BatchT],
        distance_fn: Callable[[BatchT, BatchT], np.array],
        threshold: float, scores: Iterable[float],
        metrics: dict | None = None):
        if metrics is None:
            metrics = DEFAULT_METRICS
        self.membership = self._is_sufficiently_close_to_members(reconstructed_dataset, ground_truth_dataset, dataloader_builder, distance_fn, threshold)
        self.results = {"scores": list(scores), "membership": list(self.membership)}
        self.metrics = {name: metric(self.membership, scores) for name, metric in metrics.items()}

    def _json_preprocessed_results(self: Self) -> dict:
        """Returns the raw results as a JSON-serializable dictionary.

        Returns
        -------
        json_preprocessed_results : dict
            Raw MIA results represented using JSON-serializable types.
        """

        # Nothing to do since self.results is already JSON-serializable
        return self.results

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
            for score, label in zip(self.results["mia_scores"], self.results["membership"]):
                writer.writerow({"MIA score": score, "Membership": label})


    def _is_sufficiently_close_to_members(
        reconstructed_dataset: MIADataset,
        ground_truth_dataset: MIADataset,
        dataloader_builder: DataloaderBuilder[BatchT],
        dist_fn: Callable[[BatchT, BatchT], np.ndarray],
        threshold: float,
    ) -> list[bool]:
        """Returns a list of booleans indicating whether each reconstructed sample
        is sufficiently close to any member of the training set.

        Parameters
        ----------
        reconstructed_dataset : MIADataset
            Dataset containing the reconstructed samples.
        ground_truth_dataset : MIADataset
            Dataset containing the full training samples.
        dist_fn : Callable[[BatchT, BatchT], np.ndarray]
            Function to compute the distance between a reconstructed sample and
            all ground truth samples. Expected to return an array of shape (n_ground_truth,).
        threshold : float
            Distance threshold below which a reconstructed sample is considered
            close enough to a ground truth member.

        Returns
        -------
        sufficiently_close_to_members : list[bool]
            List of booleans indicating whether each reconstructed sample is
            sufficiently close to any member of the ground truth dataset.
        """

        # serves as membership labels 
        sufficiently_close_to_members = []


        # User provided dataloader builder for arrow table dataset
        reconstructed_dataloader = dataloader_builder(reconstructed_dataset)
        ground_truth_dataloader = dataloader_builder(ground_truth_dataset)

        for reconstructed_batch in reconstructed_dataloader:
            print("Reconstructed batch:", reconstructed_batch)
            # For each reconstructed batch, check against all ground truth batches
            batch_size = len(reconstructed_batch["text"])
            batch_is_close = np.zeros(batch_size, dtype=bool)
            for ground_truth_batch in ground_truth_dataloader:
                # dist_fn returns shape (n_reconstructed, n_ground_truth)
                distances = dist_fn(reconstructed_batch, ground_truth_batch)
                print (distances)
                # A reconstructed sample is close if it's within threshold of ANY ground truth sample
                batch_is_close |= np.any(distances <= threshold, axis=1)

                # Early exit: no need to check further if all samples are already close
                if batch_is_close.all():
                    break

            sufficiently_close_to_members.extend(batch_is_close.tolist())
        return sufficiently_close_to_members

#ApproximateAttributionReconstructedDataset: MIADataset = ReconstructedDataset + sufficiently_close_to_members column


#ReconstructionMetrics(OriginDataset, (ReconstructedDataset, scores)):

#ReconstructedDataset --> LabeledReconstructedDataset (with membership labels)