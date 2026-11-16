# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Computation, storing, and export of performance metrics for reconstruction attacks."""

import csv
import json
import logging
import math
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any, Generic, Self

import numpy as np

from paname.io.dataset import DataloaderBuilder, PanameDataset, raise_if_non_deterministic_dataloader
from paname.metrics.base import ExtractionTechniqueResults
from paname.metrics.metrics import (
    precision_count_curve,
    precision_count_delta_curve,
    reconstruction_count,
    reconstruction_precision,
)
from paname.typing import BatchT


logger = logging.getLogger(__name__)


# Default metrics computed from the success labels and normalized scores of the retained reconstructed samples.
# Count and the numbers of candidates and targets are always computed.
DEFAULT_METRICS = {
    "Precision": reconstruction_precision,
}

DESCRIBE_METRICS = {
    "Precision": "Fraction of the retained reconstructed samples matching at least one eligible target sample "
    "(distance <= distance threshold δ). In targeted attacks, the eligible targets of a candidate generated from "
    "auxiliary knowledge k are the targets of k; otherwise, every target is eligible.",
    "Count": "Number of distinct target samples matched (distance <= distance threshold δ) by at least one retained "
    "reconstructed sample. A single reconstructed sample may match several targets. Every candidate is compared to "
    "every target, whatever their k. In targeted attacks, a target consistent with several k appears once per k, "
    "and is counted once per k.",
    "#Candidates": "Number of retained reconstructed samples, i.e. not filtered out by the attack (score > -inf).",
    "#Targets": "Number of samples in the target dataset (in targeted attacks, one per (target, k) pair).",
}

# Categories of representative (reconstructed, closest eligible target) pairs
REPRESENTATIVE_PAIRS = {
    "success_closest_to_threshold": "Successful reconstructions closest to the distance threshold δ "
    "(largest distances)",
    "success_closest_to_target": "Successful reconstructions closest to their target (smallest distances)",
    "failure_closest_to_threshold": "Failed reconstructions closest to the distance threshold δ (smallest distances)",
    "around_1.5_threshold": "Reconstructions with a distance closest to 1.5δ",
    "around_2_threshold": "Reconstructions with a distance closest to 2δ",
}


# TODO: the ground truth dataset does not need to contain non members, it could be a simple arrow dataset
# rather than a PanameDataset. Similarly, the reconstructed dataset does not need a membership column (assumed at 0).
class ReconstructionResult(ExtractionTechniqueResults, Generic[BatchT]):
    """Handles the computation, storing, and export of results and performance metrics
    for reconstruction attacks.

    A reconstructed sample is a successful reconstruction of a target sample if their distance
    is lower than or equal to ``threshold``. A reconstructed sample may match several target samples.

    Reconstructed samples with a score of ``-inf`` are considered filtered out by the attack and ignored by all
    metrics. The scores of the other reconstructed samples are min-max normalized between 0 and 1.

    If both datasets contain the column ``k_column``, the attack is considered targeted: this column
    holds the auxiliary knowledge ``k`` that produced each reconstructed sample, and the auxiliary knowledge
    each target sample is consistent with. Precision then only compares a candidate generated from ``k``
    to the targets of ``k``, and metrics are also decomposed per ``k``. Count compares every candidate to
    the whole target dataset. Otherwise, the attack is considered untargeted and every candidate is compared
    to the whole target dataset. Every ``k`` of the reconstructed samples must appear in the target dataset.
    A target sample consistent with several ``k`` (overlapping target sets) must appear once per ``k``, i.e. one
    row per (target, ``k``) pair: Count and the number of targets then count each such row.

    Distances must be computed on both datasets in the same order: dataloaders must neither shuffle nor drop
    samples; reordering the batches would silently yield wrong results. This is checked for torch DataLoaders,
    other dataloader types are not inspected. ``nan`` distances are treated as non-matching (``inf``), with a
    warning.

    Parameters
    ----------
    ground_truth_dataset : PanameDataset
        Target dataset, i.e. the training samples the attack can be expected to reconstruct.
    reconstructed_dataset : PanameDataset
        Reconstructed samples.
    dataloader_builder : DataloaderBuilder
        Builds the dataloaders used to compute distances on both datasets. They must preserve the order of
        the samples and yield all of them (no shuffling, no ``drop_last``).
    distance_fn : Callable[[BatchT, BatchT], Any]
        Function computing the distances between a batch of reconstructed samples and a batch of
        target samples, as an array-like (e.g. numpy array or torch tensor) of shape (n_reconstructed, n_targets).
    threshold : float
        Distance threshold below which (inclusive) a reconstructed sample matches a target sample.
    scores : array-like of shape (n_reconstructed,), dtype=floating
        Scores of the reconstructed samples (a higher score means a higher confidence of the attack).
        A score of ``-inf`` means that the attack filtered out the reconstructed sample.
    metrics : dict, default=None
        Performance metrics to compute from the reconstructed samples.
        Keys are strings containing the names of the metrics; the corresponding
        values are callables implementing the metrics.
        Each callable must take two arguments: the success labels of the reconstructed samples
        (``success``) and their normalized scores (``scores``), excluding filtered out samples.
        If set to ``None``, the default metrics stored in the global variable ``DEFAULT_METRICS`` are used.
        Count and the numbers of candidates and targets (see ``DESCRIBE_METRICS``) do not depend on this
        argument: they are always computed.
    k_column : str, default="k"
        Name of the column holding the auxiliary knowledge in both datasets (e.g. prompts, or integer ids after
        normalizing prompts), without missing values. Values are compared as strings (``1`` and ``"1"`` are the same
        ``k``). A target consistent with several ``k`` appears once per ``k`` in the target dataset. If the column
        is missing from one of the datasets, a warning is emitted and the attack is evaluated as untargeted.
    delta_grid : array-like of floats, default=None
        Distance thresholds swept for the curves as a function of the threshold.
        If set to ``None``, 21 values evenly spaced between 0 and twice ``threshold`` are used.
    n_representative_pairs : int, default=5
        Number of (reconstructed, target) pairs reported in each category of ``REPRESENTATIVE_PAIRS``.

    Raises
    ------
    ValueError
        If the scores are invalid, if a ``k`` of the reconstructed samples does not appear in the target dataset,
        if ``k`` values are missing, or if the dataloaders do not yield every sample exactly once and in order.

    Attributes
    ----------
    ground_truth_dataset, reconstructed_dataset : PanameDataset
        The target and reconstructed datasets, as given.
    dataloader_builder : DataloaderBuilder
        The dataloader builder, as given.
    distance_fn : Callable[[BatchT, BatchT], Any]
        The distance function, as given.
    threshold : float
        The distance threshold, as given.
    k_column : str
        Name of the auxiliary knowledge column, as given.
    delta_grid : np.ndarray
        Distance thresholds swept for the curves as a function of the threshold (sorted, including ``threshold``).
    success : list[bool]
        Success labels of the reconstructed samples (``True`` means that the sample is not filtered out and
        matches at least one eligible target sample).
    membership : list[bool]
        Alias of ``success``, kept for backward compatibility.
    scores : np.ndarray
        Scores of the reconstructed samples, min-max normalized between 0 and 1 (``nan`` if filtered out).
    raw_scores : np.ndarray
        Scores of the reconstructed samples, as given.
    targeted : bool
        Whether the attack is evaluated as a targeted attack (i.e. ``k_column`` is in both datasets).
    metrics : dict
        Performance metrics, stored as a metric_name -> metric_value map.
    results : dict
        Raw reconstruction results:

        - ``parameters``: the distance threshold, whether the attack is evaluated as targeted, and the auxiliary
          knowledge column (``None`` if untargeted);
        - ``k``: auxiliary knowledge of each reconstructed sample (``None`` values if untargeted);
        - ``scores``, ``raw_scores``, ``filtered``, ``success``, ``min_distance`` and ``matched_target``:
          per reconstructed sample, its normalized and raw scores, whether it is filtered out, its success,
          distance to its closest target and index of this target;
        - ``pr_curve_tau``: precision and count for each normalized score threshold ``tau``, at fixed
          ``threshold``;
        - ``curve_delta``: precision and count for each distance threshold ``delta``, keeping all retained
          candidates;
        - ``per_k``: for each ``k`` (targeted only), precision, count, number of candidates and of targets, and
          the two curves above (``pr_curve_tau`` and ``curve_delta``). Precision only considers the candidates of
          ``k``; count considers the targets of ``k`` matched by a candidate of any ``k``;
        - ``representative_pairs``: representative (reconstructed, target) pairs for each category
          of ``REPRESENTATIVE_PAIRS``.

    Examples
    --------
    Targeted evaluation, with the prefix id that produced each candidate and the prefix id each target is
    consistent with (``k`` could also be the prefix itself, as a string):

    >>> candidates = PanameDataset(datasets.Dataset.from_dict(
    ...     {"text": generated_texts, "k": candidate_prefix_ids, "membership": [0] * len(generated_texts)}))
    >>> targets = PanameDataset(datasets.Dataset.from_dict(
    ...     {"text": training_texts, "k": target_prefix_ids, "membership": [1] * len(training_texts)}))
    >>> result = ReconstructionResult(targets, candidates, dataloader_builder, distance_fn, 0.1, scores)
    >>> result.metrics["Precision"], result.metrics["Count"], result.results["per_k"]
    """

    def __init__(
        self: Self,
        ground_truth_dataset: PanameDataset,
        reconstructed_dataset: PanameDataset,
        dataloader_builder: DataloaderBuilder[BatchT],
        distance_fn: Callable[[BatchT, BatchT], Any],
        threshold: float,
        scores: Iterable[float],
        metrics: dict | None = None,
        k_column: str = "k",
        delta_grid: Iterable[float] | None = None,
        n_representative_pairs: int = 5,
    ):
        super().__init__()

        self.reconstructed_dataset = reconstructed_dataset
        self.ground_truth_dataset = ground_truth_dataset
        self.dataloader_builder = dataloader_builder
        self.distance_fn = distance_fn
        self.threshold = threshold
        self.k_column = k_column
        if delta_grid is None:
            delta_grid = np.linspace(0.0, 2 * threshold, 21)
        self.delta_grid = np.unique(np.append(np.asarray(list(delta_grid), dtype=float), threshold))
        # Floating point type of the distances (set by the distance pass): thresholds are compared in this type
        self._distance_dtype = np.dtype(np.float64)
        # Whether the nan-distance warning has been emitted (the distance pass may be re-run for other thresholds)
        self._warned_nan = False

        self.raw_scores = np.asarray(list(scores), dtype=float)
        if len(self.raw_scores) != len(reconstructed_dataset):
            raise ValueError(
                f"Got {len(self.raw_scores)} scores for {len(reconstructed_dataset)} reconstructed samples."
            )
        if np.isnan(self.raw_scores).any() or (self.raw_scores == np.inf).any():
            raise ValueError("Scores should be finite, or -inf for reconstructed samples filtered out by the attack.")
        self._retained = self.raw_scores > -np.inf
        self.scores = _min_max_normalize(self.raw_scores, self._retained)

        # Auxiliary knowledge, encoded as integer codes indexing ``k_values``
        self._k_values: list[Any] = []
        self._reconstructed_k, self._target_k = self._get_k_values()
        self.targeted = self._reconstructed_k is not None

        self._min_distance, self._matched_target, self._target_min_distance, target_best_scores = (
            self._compute_distances([threshold])
        )
        self._target_best_score = target_best_scores[:, 0]
        success = self._retained & (self._min_distance <= self._in_distance_dtype(threshold))
        self.success = success.tolist()

        self.results = {
            "parameters": {
                "threshold": threshold,
                "targeted": self.targeted,
                "k_column": k_column if self.targeted else None,
            },
            "k": self._candidate_k_values(),
            "scores": self.scores.tolist(),
            "raw_scores": self.raw_scores.tolist(),
            "filtered": (~self._retained).tolist(),
            "success": self.success,
            "min_distance": self._min_distance.tolist(),
            "matched_target": self._matched_target.tolist(),
            "pr_curve_tau": self._pr_curve_tau(success),
            "curve_delta": self._curve_delta(),
            "per_k": self._per_k(success) if self.targeted else {},
            "representative_pairs": self._representative_pairs(n_representative_pairs),
        }

        if metrics is None:
            metrics = DEFAULT_METRICS
        retained_success = success[self._retained].tolist()
        retained_scores = self.scores[self._retained].tolist()
        self.metrics = {name: metric(retained_success, retained_scores) for name, metric in metrics.items()}
        self.metrics |= {
            "Count": reconstruction_count(self._target_best_score),
            "#Candidates": int(self._retained.sum()),
            "#Targets": len(self._target_best_score),
        }

    @property
    def membership(self: Self) -> list[bool]:
        """Alias of ``success``, kept for backward compatibility.

        Returns
        -------
        membership : list[bool]
            Success labels of the reconstructed samples.
        """

        return self.success

    def pr_curve_tau_at_delta(
        self: Self,
        delta: float,
        candidates: np.ndarray | None = None,
        targets: np.ndarray | None = None,
    ) -> list[dict[str, float]]:
        """Computes precision and count for each normalized score threshold, at a given distance threshold.

        See :meth:`pr_curves_tau_at_deltas`, which computes the curves at several distance thresholds in a
        single pass over the distances.

        Parameters
        ----------
        delta : float
            Distance threshold: a retained candidate successfully reconstructs a target sample when their
            distance is lower than or equal to ``delta``.
        candidates : np.ndarray, default=None
            Reconstructed samples to consider (e.g. those of one ``k``), among the retained ones.
            If set to ``None``, all retained reconstructed samples are considered.
        targets : np.ndarray, default=None
            Target samples to consider for the count (e.g. those of one ``k``).
            If set to ``None``, all target samples are considered.

        Returns
        -------
        curve : list[dict[str, float]]
            One point per distinct score ``tau`` (decreasing), keeping candidates with a score >= ``tau``.

        Raises
        ------
        ValueError
            If ``delta`` is negative or not finite.
        """

        return self.pr_curves_tau_at_deltas([delta], candidates, targets)[0]

    def pr_curves_tau_at_deltas(
        self: Self,
        deltas: Sequence[float],
        candidates: np.ndarray | None = None,
        targets: np.ndarray | None = None,
    ) -> list[list[dict[str, float]]]:
        """Computes precision and count for each normalized score threshold, at several distance thresholds.

        Unlike the stored ``results["pr_curve_tau"]`` curve (computed at the distance threshold ``threshold``),
        the count depends on per-target best scores that are only known at ``threshold``: they are recomputed for
        all ``deltas`` in a single additional pass over the distances (none if every delta equals ``threshold``).

        Parameters
        ----------
        deltas : sequence of floats
            Distance thresholds: a retained candidate successfully reconstructs a target sample when their
            distance is lower than or equal to the distance threshold.
        candidates : np.ndarray, default=None
            Reconstructed samples to consider (e.g. those of one ``k``), among the retained ones.
            If set to ``None``, all retained reconstructed samples are considered.
        targets : np.ndarray, default=None
            Target samples to consider for the count (e.g. those of one ``k``).
            If set to ``None``, all target samples are considered.

        Returns
        -------
        curves : list[list[dict[str, float]]]
            For each distance threshold of ``deltas`` (in the same order), one point per distinct score ``tau``
            (decreasing), keeping candidates with a score >= ``tau``.

        Raises
        ------
        ValueError
            If a distance threshold is negative or not finite.
        """

        deltas = [float(delta) for delta in deltas]
        invalid = [delta for delta in deltas if not math.isfinite(delta) or delta < 0]
        if invalid:
            raise ValueError(f"Distance thresholds (delta) should be finite non-negative values, got {invalid}.")
        if all(delta == self.threshold for delta in deltas):
            target_best_scores = np.repeat(self._target_best_score[:, None], len(deltas), axis=1)
        else:
            _, _, _, target_best_scores = self._compute_distances(deltas)

        kept = self._retained if candidates is None else self._retained & candidates
        curves = []
        for i, delta in enumerate(deltas):
            success = self._retained & (self._min_distance <= self._in_distance_dtype(delta))
            best_scores = target_best_scores[:, i] if targets is None else target_best_scores[targets, i]
            precisions, counts, taus = precision_count_curve(success[kept], self.scores[kept], best_scores)
            curves.append(
                [
                    {"tau": float(tau), "precision": float(precision), "count": int(count)}
                    for tau, precision, count in zip(taus, precisions, counts, strict=True)
                ]
            )
        return curves

    def _get_k_values(self: Self) -> tuple[np.ndarray | None, np.ndarray | None]:
        """Returns the auxiliary knowledge of the reconstructed and target samples as integer codes, if available.

        The ``k`` values are converted to strings and encoded once (``k_values[code]`` is the string value), so that
        comparisons stay cheap even for long strings.

        Returns
        -------
        reconstructed_k : np.ndarray or None
            Code of the auxiliary knowledge of each reconstructed sample, ``None`` if the attack is untargeted.
        target_k : np.ndarray or None
            Code of the auxiliary knowledge of each target sample, ``None`` if the attack is untargeted.

        Raises
        ------
        ValueError
            If ``k`` values are missing, or if a ``k`` of the reconstructed samples is not in the target dataset.
        """

        in_reconstructed = self.k_column in getattr(self.reconstructed_dataset.ds, "column_names", ())
        in_ground_truth = self.k_column in getattr(self.ground_truth_dataset.ds, "column_names", ())
        if not (in_reconstructed and in_ground_truth):
            if in_reconstructed or in_ground_truth:
                missing = "target" if in_reconstructed else "reconstructed"
                logger.warning(
                    "Column '%s' is missing from the %s dataset: the attack is evaluated as an untargeted attack.",
                    self.k_column,
                    missing,
                )
            return None, None

        reconstructed_k = _k_strings(self.reconstructed_dataset, self.k_column, "reconstructed")
        target_k = _k_strings(self.ground_truth_dataset, self.k_column, "target")

        unknown = set(reconstructed_k) - set(target_k)
        if unknown:
            examples = ", ".join(repr(k) for k in sorted(unknown)[:5])
            raise ValueError(
                f"{len(unknown)} value(s) of column '{self.k_column}' of the reconstructed samples do not appear "
                f"in the target dataset (e.g. {examples}): the target dataset should contain the targets of every "
                "auxiliary knowledge used by the attack."
            )

        self._k_values = sorted(set(target_k))
        codes = {k: code for code, k in enumerate(self._k_values)}
        return (
            np.array([codes[k] for k in reconstructed_k], dtype=np.int64),
            np.array([codes[k] for k in target_k], dtype=np.int64),
        )

    def _compute_distances(
        self: Self, deltas: Sequence[float]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Computes, in a single pass over all (reconstructed, target) batches, the aggregates
        required by all metrics, at the distance thresholds ``deltas``. The full distance matrix is never stored.

        Parameters
        ----------
        deltas : sequence of floats
            Distance thresholds at which the per-target best scores are computed.

        Returns
        -------
        min_distance : np.ndarray of shape (n_reconstructed,)
            For each reconstructed sample, distance to its closest eligible target (i.e. with the same ``k`` in
            targeted attacks) (``inf`` if there is no eligible target).
        matched_target : np.ndarray of shape (n_reconstructed,)
            For each reconstructed sample, index of its closest eligible target (-1 if there is none).
        target_min_distance : np.ndarray of shape (n_targets,)
            For each target, distance to its closest retained reconstructed sample (used by the curve as a
            function of ``delta``).
        target_best_scores : np.ndarray of shape (n_targets, len(deltas))
            For each target and each distance threshold of ``deltas``, highest normalized score of the retained
            reconstructed samples matching it at this threshold (``-inf`` if none matches it).
        """

        n_reconstructed = len(self.reconstructed_dataset)
        n_targets = len(self.ground_truth_dataset)
        min_distance = np.full(n_reconstructed, np.inf)
        matched_target = np.full(n_reconstructed, -1, dtype=int)
        target_min_distance = np.full(n_targets, np.inf)
        target_best_scores = np.full((n_targets, len(deltas)), -np.inf)

        if n_reconstructed == 0 or n_targets == 0:
            return min_distance, matched_target, target_min_distance, target_best_scores

        # User provided dataloader builder for arrow table dataset
        reconstructed_dataloader = self.dataloader_builder(self.reconstructed_dataset)
        ground_truth_dataloader = self.dataloader_builder(self.ground_truth_dataset)
        _check_dataloader_order(reconstructed_dataloader)
        _check_dataloader_order(ground_truth_dataloader)
        if iter(ground_truth_dataloader) is ground_truth_dataloader:
            raise ValueError(
                "The target dataloader must be re-iterable (e.g. a DataLoader or a list of batches), not an iterator "
                "or a generator: it is iterated once per batch of reconstructed samples."
            )

        warned_nan = self._warned_nan
        start_reconstructed = 0
        for reconstructed_batch in reconstructed_dataloader:
            start_target = 0
            n_batch = 0
            for ground_truth_batch in ground_truth_dataloader:
                # dist_fn returns shape (n_reconstructed, n_ground_truth)
                distances = _to_numpy(self.distance_fn(reconstructed_batch, ground_truth_batch))
                if np.issubdtype(distances.dtype, np.floating):
                    self._distance_dtype = distances.dtype
                distances = distances.astype(np.float64)
                n_batch, n_target_batch = distances.shape
                if start_reconstructed + n_batch > n_reconstructed or start_target + n_target_batch > n_targets:
                    raise ValueError(
                        "The dataloaders yield more samples than the datasets contain: "
                        "distances must be computed on every sample exactly once, in order."
                    )
                if np.isnan(distances).any():
                    if not warned_nan:
                        logger.warning("Some distances are nan: they are treated as non-matching (inf).")
                        warned_nan = True
                    distances = np.where(np.isnan(distances), np.inf, distances)
                rows = slice(start_reconstructed, start_reconstructed + n_batch)
                cols = slice(start_target, start_target + n_target_batch)

                # Count compares every retained candidate to the whole target dataset
                retained_distances = np.where(self._retained[rows, None], distances, np.inf)
                np.minimum(target_min_distance[cols], retained_distances.min(axis=0), out=target_min_distance[cols])
                for i, delta in enumerate(deltas):
                    matching_scores = np.where(
                        retained_distances <= self._in_distance_dtype(delta), self.scores[rows, None], -np.inf
                    )
                    target_best_scores[cols, i] = np.maximum(target_best_scores[cols, i], matching_scores.max(axis=0))

                # Precision only compares a candidate generated from k to the targets of k
                if self.targeted:
                    eligible = self._reconstructed_k[rows, None] == self._target_k[None, cols]  # type: ignore
                    distances = np.where(eligible, distances, np.inf)
                closest = distances.argmin(axis=1)
                closest_distance = distances[np.arange(n_batch), closest]
                is_closer = closest_distance < min_distance[rows]
                min_distance[rows] = np.where(is_closer, closest_distance, min_distance[rows])
                matched_target[rows] = np.where(is_closer, closest + start_target, matched_target[rows])

                start_target += n_target_batch
            if start_target != n_targets:
                raise ValueError(
                    f"The target dataloader yields {start_target} samples instead of {n_targets}: "
                    "it must neither drop samples (e.g. drop_last=True) nor duplicate them."
                )
            start_reconstructed += n_batch
        if start_reconstructed != n_reconstructed:
            raise ValueError(
                f"The reconstructed dataloader yields {start_reconstructed} samples instead of {n_reconstructed}: "
                "it must neither drop samples (e.g. drop_last=True) nor duplicate them."
            )
        self._warned_nan = warned_nan

        return min_distance, matched_target, target_min_distance, target_best_scores

    def _pr_curve_tau(
        self: Self, success: np.ndarray, candidates: np.ndarray | None = None, targets: np.ndarray | None = None
    ) -> list[dict[str, float]]:
        """Computes precision and count for each normalized score threshold, at fixed distance threshold.

        Parameters
        ----------
        success : np.ndarray
            Success labels of the reconstructed samples.
        candidates : np.ndarray, default=None
            Reconstructed samples to consider (e.g. those of one ``k``), among the retained ones.
            If set to ``None``, all retained reconstructed samples are considered.
        targets : np.ndarray, default=None
            Target samples to consider for the count (e.g. those of one ``k``).
            If set to ``None``, all target samples are considered.

        Returns
        -------
        curve : list[dict[str, float]]
            One point per distinct score ``tau`` (decreasing), keeping candidates with a score >= ``tau``.
        """

        candidates = self._retained if candidates is None else self._retained & candidates
        best_scores = self._target_best_score if targets is None else self._target_best_score[targets]
        precisions, counts, taus = precision_count_curve(success[candidates], self.scores[candidates], best_scores)
        return [
            {"tau": float(tau), "precision": float(precision), "count": int(count)}
            for tau, precision, count in zip(taus, precisions, counts, strict=True)
        ]

    def _curve_delta(
        self: Self, candidates: np.ndarray | None = None, targets: np.ndarray | None = None
    ) -> list[dict[str, float]]:
        """Computes precision and count for each distance threshold of ``delta_grid``, keeping all retained
        candidates.

        Parameters
        ----------
        candidates : np.ndarray, default=None
            Reconstructed samples to consider (e.g. those of one ``k``), among the retained ones.
            If set to ``None``, all retained reconstructed samples are considered.
        targets : np.ndarray, default=None
            Target samples to consider for the count (e.g. those of one ``k``).
            If set to ``None``, all target samples are considered.

        Returns
        -------
        curve : list[dict[str, float]]
            One point per distance threshold ``delta`` of ``delta_grid`` (increasing).
        """

        kept = self._retained if candidates is None else self._retained & candidates
        target_min_distance = self._target_min_distance if targets is None else self._target_min_distance[targets]
        # Distance thresholds are compared in the type of the distances, but reported as given
        deltas = np.array([self._in_distance_dtype(delta) for delta in self.delta_grid])
        precisions, counts, compared_deltas = precision_count_delta_curve(
            self._min_distance[kept], target_min_distance, deltas
        )
        indices = np.searchsorted(compared_deltas, deltas)
        return [
            {"delta": float(delta), "precision": float(precisions[i]), "count": int(counts[i])}
            for delta, i in zip(self.delta_grid, indices, strict=True)
        ]

    def _in_distance_dtype(self: Self, value: float) -> float:
        """Rounds a distance threshold to the floating point type of the distances, so that a distance equal to the
        threshold in that type (e.g. ``float32(0.1)``) matches it. Torch ``bfloat16`` distances are compared in
        ``float32``.

        Parameters
        ----------
        value : float
            Distance threshold.

        Returns
        -------
        value : float
            The threshold, rounded to the type of the distances.
        """

        return float(np.asarray(value, dtype=self._distance_dtype))

    def _candidate_k_values(self: Self) -> list[Any]:
        """Returns the auxiliary knowledge of each reconstructed sample, ``None`` if the attack is untargeted.

        Returns
        -------
        k : list[Any]
            Auxiliary knowledge of each reconstructed sample.
        """

        if self._reconstructed_k is None:
            return [None] * len(self.scores)
        return [self._k_values[code] for code in self._reconstructed_k]

    def _per_k(self: Self, success: np.ndarray) -> dict[str, dict[str, Any]]:
        """Decomposes the metrics and curves per auxiliary knowledge ``k``.

        Parameters
        ----------
        success : np.ndarray
            Success labels of the reconstructed samples.

        Returns
        -------
        per_k : dict[str, dict[str, Any]]
            For each ``k``: precision and count at fixed distance threshold, number of retained candidates and
            number of targets, and the curves varying ``tau`` (``pr_curve_tau``) and ``delta`` (``curve_delta``).
            Precision only considers the candidates of ``k``; count only considers the targets of ``k``, matched by
            any retained candidate.
        """

        per_k = {}
        for code, k in enumerate(self._k_values):
            candidates = self._retained & (self._reconstructed_k == code)
            targets = self._target_k == code
            per_k[str(k)] = {
                "precision": reconstruction_precision(success[candidates]),
                "count": reconstruction_count(self._target_best_score[targets]),
                "#candidates": int(candidates.sum()),
                "#targets": int(targets.sum()),
                "pr_curve_tau": self._pr_curve_tau(success, candidates, targets),
                "curve_delta": self._curve_delta(candidates, targets),
            }
        return per_k

    def _representative_pairs(self: Self, n_pairs: int) -> dict[str, list[dict[str, Any]]]:
        """Selects representative (reconstructed, closest eligible target) pairs, to give a qualitative
        sense of the distance threshold.

        Parameters
        ----------
        n_pairs : int
            Number of pairs in each category.

        Returns
        -------
        pairs : dict[str, list[dict[str, Any]]]
            For each category of ``REPRESENTATIVE_PAIRS``, the selected pairs.
        """

        has_target = self._retained & np.isfinite(self._min_distance)
        success = has_target & (self._min_distance <= self._in_distance_dtype(self.threshold))
        failure = has_target & ~success
        # (eligible candidates, sort key: smallest first)
        selections = {
            "success_closest_to_threshold": (success, -self._min_distance),
            "success_closest_to_target": (success, self._min_distance),
            "failure_closest_to_threshold": (failure, self._min_distance),
            "around_1.5_threshold": (has_target, np.abs(self._min_distance - 1.5 * self.threshold)),
            "around_2_threshold": (has_target, np.abs(self._min_distance - 2 * self.threshold)),
        }

        pairs = {}
        for category, (eligible, key) in selections.items():
            indices = np.flatnonzero(eligible)
            indices = indices[np.argsort(key[indices], kind="stable")][:n_pairs]
            pairs[category] = [
                {
                    "reconstructed_index": int(i),
                    "target_index": int(self._matched_target[i]),
                    "distance": float(self._min_distance[i]),
                    "score": float(self.scores[i]),
                }
                for i in indices
            ]
        return pairs

    def to_json(self: Self, file_path: str = "results.json", write_results: bool = False):
        """Writes the computed metrics and (optionally) the raw results to a JSON-formatted file.
        Non-finite floats (e.g. a ``nan`` precision) are written as ``null``, so that the file is valid JSON.

        Parameters
        ----------
        file_path : str, default=``"results.json"``
            Path to the output file.
        write_results : bool, default=False
            If true, the raw results are included in the output file.
            Otherwise, only the performance metrics are exported.
        """

        metrics = _replace_non_finite(self.metrics)
        to_write = {"metrics": metrics, "results": self._json_preprocessed_results()} if write_results else metrics
        with open(file_path, "w", encoding="utf-8") as file:
            file.write(json.dumps(to_write))

    def _json_preprocessed_results(self: Self) -> dict:
        """Returns the raw results as a JSON-serializable dictionary.

        Returns
        -------
        json_preprocessed_results : dict
            Raw reconstruction results represented using JSON-serializable types
            (non-finite floats are replaced by ``None``).
        """

        return _replace_non_finite(self.results)

    def _write_results_to_csv(self: Self, file_path: str = "results.csv"):
        """Writes the per-reconstructed-sample raw results to a CSV-formatted file.

        Curves, decomposition per ``k`` and representative pairs are written to sibling files
        suffixed by ``_pr_curve_tau``, ``_curve_delta``, ``_per_k``, ``_per_k_pr_curve_tau``,
        ``_per_k_curve_delta`` (targeted attacks only) and ``_representative_pairs``.

        Parameters
        ----------
        file_path : str, default=``"results.csv"``
            Path to the output file.
        """

        columns = {
            "scores": "Score",
            "raw_scores": "Raw score",
            "filtered": "Filtered",
            "k": "k",
            "success": "Success",
            "min_distance": "Min distance",
            "matched_target": "Matched target",
        }
        rows = [
            dict(zip(columns, values, strict=True))
            for values in zip(*(self.results[key] for key in columns), strict=True)
        ]
        _write_csv(file_path, rows, columns)

        path = Path(file_path)

        def sibling(suffix: str) -> str:
            return str(path.with_name(f"{path.stem}_{suffix}{path.suffix or '.csv'}"))

        curve_columns = {"precision": "Precision", "count": "Count"}
        _write_csv(sibling("pr_curve_tau"), self.results["pr_curve_tau"], {"tau": "Tau"} | curve_columns)
        _write_csv(sibling("curve_delta"), self.results["curve_delta"], {"delta": "Delta"} | curve_columns)
        if self.targeted:
            per_k = self.results["per_k"]
            _write_csv(
                sibling("per_k"),
                [{"k": k} | values for k, values in per_k.items()],
                {"k": "k"} | curve_columns | {"#candidates": "#Candidates", "#targets": "#Targets"},
            )
            for curve, parameter in (("pr_curve_tau", "tau"), ("curve_delta", "delta")):
                _write_csv(
                    sibling(f"per_k_{curve}"),
                    [{"k": k} | point for k, values in per_k.items() for point in values[curve]],
                    {"k": "k", parameter: parameter.capitalize()} | curve_columns,
                )
        _write_csv(
            sibling("representative_pairs"),
            [
                {"category": category} | pair
                for category, pairs in self.results["representative_pairs"].items()
                for pair in pairs
            ],
            {
                "category": "Category",
                "reconstructed_index": "Reconstructed index",
                "target_index": "Target index",
                "distance": "Distance",
                "score": "Score",
            },
        )


def _k_strings(dataset: PanameDataset, k_column: str, dataset_name: str) -> list[str]:
    """Returns the auxiliary knowledge values of a dataset as strings.

    Parameters
    ----------
    dataset : PanameDataset
        Dataset holding the auxiliary knowledge column.
    k_column : str
        Name of the auxiliary knowledge column.
    dataset_name : str
        Name of the dataset, for error messages.

    Returns
    -------
    k : list[str]
        Auxiliary knowledge of each sample, as strings.

    Raises
    ------
    ValueError
        If some values are missing (``None`` or ``nan``).
    """

    values = _column_values(dataset, k_column)
    if any(value is None or (isinstance(value, float) and math.isnan(value)) for value in values):
        raise ValueError(f"Column '{k_column}' of the {dataset_name} dataset has missing values.")
    return [str(value) for value in values]


def _column_values(dataset: PanameDataset, column: str) -> list[Any]:
    """Returns the values of a column as Python objects, whatever the format of the dataset (e.g. torch).

    Parameters
    ----------
    dataset : PanameDataset
        Dataset holding the column.
    column : str
        Name of the column.

    Returns
    -------
    values : list[Any]
        Values of the column.
    """

    ds = dataset.ds
    if hasattr(ds, "with_format"):
        ds = ds.with_format(None)  # type: ignore
    values: Any = ds[column]  # type: ignore
    return values.tolist() if hasattr(values, "tolist") else list(values)


def _check_dataloader_order(dataloader: Any) -> None:
    """Raises an error if a PyTorch dataloader shuffles or drops samples.

    Other dataloader types are not inspected: they must yield every sample exactly once, in dataset order,
    otherwise the results are silently wrong.

    Parameters
    ----------
    dataloader : Any
        Dataloader built by the user provided dataloader builder.
    """

    try:
        from torch.utils.data import DataLoader  # pylint: disable=import-outside-toplevel
    except ImportError:
        return
    if isinstance(dataloader, DataLoader):
        raise_if_non_deterministic_dataloader(dataloader)


def _min_max_normalize(scores: np.ndarray, retained: np.ndarray) -> np.ndarray:
    """Min-max normalizes the retained scores between 0 and 1.

    Parameters
    ----------
    scores : np.ndarray
        Scores of the reconstructed samples.
    retained : np.ndarray
        Whether each reconstructed sample is kept.

    Returns
    -------
    normalized_scores : np.ndarray
        Normalized scores, ``nan`` for samples that are not kept. If all kept scores are equal, they are set to 1.
    """

    normalized = np.full(len(scores), np.nan)
    if not retained.any():
        return normalized
    low, high = scores[retained].min(), scores[retained].max()
    normalized[retained] = (scores[retained] - low) / (high - low) if high > low else 1.0
    return normalized


def _to_numpy(distances: Any) -> np.ndarray:
    """Converts a distance matrix (e.g. a torch tensor) to a numpy array, keeping its floating point type.

    Parameters
    ----------
    distances : Any
        Distance matrix of shape (n_reconstructed, n_targets).

    Returns
    -------
    distances : np.ndarray
        Distance matrix as a numpy array (torch ``bfloat16``, which numpy does not support, becomes ``float32``).
    """

    if hasattr(distances, "detach"):
        distances = distances.detach().cpu()
        try:
            distances = distances.numpy()
        except TypeError:  # e.g. bfloat16
            distances = distances.float().numpy()
    return np.asarray(distances)


def _replace_non_finite(value: Any) -> Any:
    """Recursively replaces non-finite floats by ``None``.

    Parameters
    ----------
    value : Any
        JSON-like structure.

    Returns
    -------
    value : Any
        The same structure, where non-finite floats are replaced by ``None``.
    """

    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _replace_non_finite(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_replace_non_finite(item) for item in value]
    return value


def _write_csv(file_path: str, rows: list[dict[str, Any]], columns: dict[str, str]) -> None:
    """Writes rows to a CSV-formatted file.

    Parameters
    ----------
    file_path : str
        Path to the output file.
    rows : list[dict[str, Any]]
        Rows to write, as key -> value maps.
    columns : dict[str, str]
        Keys of the rows to write, mapped to their column names in the file.
    """

    with open(file_path, "w", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(columns.values())
        writer.writerows([row[key] for key in columns] for row in rows)
