# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Unit tests for reconstruction metrics."""

import csv
import json
import logging
import math
from typing import Any

import datasets
import numpy as np
import pytest
import torch

from paname.io.dataset import DataLoader, PanameDataset
from paname.metrics.metrics import (
    precision_count_curve,
    precision_count_delta_curve,
    reconstruction_count,
    reconstruction_precision,
)
from paname.metrics.reconstruction import DEFAULT_METRICS, ReconstructionResult
from tests.unit.reconstruction_data import (
    TEXT_CANDIDATE_K,
    TEXT_CANDIDATES,
    TEXT_SCORES,
    TEXT_TARGET_K,
    TEXT_TARGETS,
    TEXT_THRESHOLD,
    hamming_distance,
    make_image_result,
    make_text_dataloader_builder,
    make_text_result,
    text_dataloader_builder,
    text_dataset,
)


def make_dataset(n_samples: int, membership: list[int]) -> PanameDataset:
    ds = datasets.Dataset.from_dict(
        {
            "text": ["hello"] * n_samples,
            "membership": membership,
        }
    )
    return PanameDataset(ds=ds)


@pytest.fixture(name="dummy_dataloader_builder")
def dummy_dataloader_builder_fixture():
    """Returns a deterministic dataloader builder (PyTorch)."""

    def _build(dataset: PanameDataset) -> DataLoader:
        def collate(batch: Any) -> dict[str, np.ndarray]:
            text_batch = np.array([item["text"] for item in batch])
            return {"text": text_batch}

        arrow_ds = dataset.ds
        return DataLoader(
            arrow_ds,  # type: ignore
            batch_size=2,
            shuffle=False,
            drop_last=False,
            collate_fn=collate,
        )

    return _build


@pytest.fixture(name="reconstruction_datasets")
def reconstruction_datasets_fixture():
    reconstructed = make_dataset(n_samples=4, membership=[0] * 4)
    ground_truth = make_dataset(n_samples=3, membership=[1] * 3)
    return reconstructed, ground_truth


def make_reconstruction_result(
    reconstructed,
    ground_truth,
    dataloader_builder,
    dist_fn,
    threshold=0.5,
) -> ReconstructionResult:
    scores = [0.0] * len(reconstructed)
    return ReconstructionResult(
        ground_truth_dataset=ground_truth,
        reconstructed_dataset=reconstructed,
        dataloader_builder=dataloader_builder,
        distance_fn=dist_fn,
        threshold=threshold,
        scores=scores,
        metrics={},  # no metric from the success labels and scores (Count and the numbers are still computed)
    )


def test_is_sufficiently_close_all_close(reconstruction_datasets, dummy_dataloader_builder):
    """All reconstructed samples are close to at least one ground truth sample."""
    reconstructed, ground_truth = reconstruction_datasets

    def dist_fn(a, b):
        return np.zeros((len(a["text"]), len(b["text"])))

    result = make_reconstruction_result(reconstructed, ground_truth, dummy_dataloader_builder, dist_fn)

    assert result.membership == [True, True, True, True]


def test_is_sufficiently_close_none_close(reconstruction_datasets, dummy_dataloader_builder):
    """No reconstructed sample is close to any ground truth sample."""
    reconstructed, ground_truth = reconstruction_datasets

    def dist_fn(a, b):
        return np.full((len(a["text"]), len(b["text"])), 999.0)

    result = make_reconstruction_result(reconstructed, ground_truth, dummy_dataloader_builder, dist_fn)

    assert result.membership == [False, False, False, False]


def test_is_sufficiently_close_at_threshold(reconstruction_datasets, dummy_dataloader_builder):
    """Samples exactly at the threshold are considered close (<=)."""
    reconstructed, ground_truth = reconstruction_datasets

    def dist_fn(a, b):
        return np.full((len(a["text"]), len(b["text"])), 0.5)

    result = make_reconstruction_result(reconstructed, ground_truth, dummy_dataloader_builder, dist_fn)

    assert result.membership == [True, True, True, True]


def test_is_sufficiently_close_mixed(reconstruction_datasets, dummy_dataloader_builder):
    """Some reconstructed samples are close, others are not."""
    reconstructed, ground_truth = reconstruction_datasets
    call_count = 0

    def dist_fn(a, b):
        nonlocal call_count
        distances = np.full((len(a["text"]), len(b["text"])), 999.0)
        if call_count % 2 == 0:
            distances[0, :] = 0.0
        call_count += 1
        return distances

    result = make_reconstruction_result(reconstructed, ground_truth, dummy_dataloader_builder, dist_fn)

    # Batches of 2: dist_fn is called for (candidates 0-1, targets 0-1), (candidates 0-1, target 2),
    # (candidates 2-3, targets 0-1) and (candidates 2-3, target 2). Even calls make the first candidate
    # of the batch close to targets 0-1, i.e. candidates 0 and 2.
    assert call_count == 4
    assert result.membership == [True, False, True, False]


# Metric functions


def test_reconstruction_precision():
    """Precision over all candidates, and over candidates with a score >= tau."""

    success = [True, False, True, False]
    scores = [0.9, 0.8, 0.7, 0.1]
    assert reconstruction_precision(success) == 0.5
    assert reconstruction_precision(success, scores, tau=0.85) == 1.0
    assert reconstruction_precision(success, scores, tau=0.75) == 0.5
    assert reconstruction_precision(success, scores, tau=0.7) == pytest.approx(2 / 3)
    assert math.isnan(reconstruction_precision(success, scores, tau=1.0))
    assert math.isnan(reconstruction_precision([]))


def test_reconstruction_precision_invalid_inputs():
    """tau requires scores of the same length as success."""

    with pytest.raises(ValueError, match="scores are required"):
        reconstruction_precision([True], tau=0.5)
    with pytest.raises(ValueError, match="different lengths"):
        reconstruction_precision([True, False], [0.5], tau=0.5)


def test_reconstruction_count():
    """Unmatched targets (-inf) are never counted; tau keeps targets with a best score >= tau."""

    best_scores = [1.0, 0.5, 0.0, -np.inf]
    assert reconstruction_count(best_scores) == 3
    assert reconstruction_count(best_scores, tau=0.5) == 2
    assert reconstruction_count(best_scores, tau=0.0) == 3
    assert reconstruction_count(best_scores, tau=-np.inf) == 3
    assert reconstruction_count([]) == 0


def test_precision_count_curve():
    """One point per distinct score in decreasing order; tied candidates enter together."""

    success = [True, False, True, False]
    scores = [0.9, 0.5, 0.5, 0.1]
    best_scores = [0.9, 0.5, -np.inf]
    precisions, counts, thresholds = precision_count_curve(success, scores, best_scores)
    assert thresholds.tolist() == [0.9, 0.5, 0.1]
    assert precisions.tolist() == pytest.approx([1.0, 2 / 3, 0.5])
    assert counts.tolist() == [1, 2, 2]


def test_precision_count_curve_matches_pointwise_metrics():
    """The curve equals reconstruction_precision and reconstruction_count at every threshold."""

    rng = np.random.default_rng(0)
    success = rng.random(50) < 0.4
    scores = rng.integers(0, 10, 50).astype(float)  # many ties
    best_scores = np.where(rng.random(30) < 0.5, rng.integers(0, 10, 30).astype(float), -np.inf)
    precisions, counts, thresholds = precision_count_curve(success, scores, best_scores)
    for precision, count, tau in zip(precisions, counts, thresholds, strict=True):
        assert precision == pytest.approx(reconstruction_precision(success, scores, tau=tau))
        assert count == reconstruction_count(best_scores, tau=tau)


def test_precision_count_curve_edge_cases():
    """Empty inputs return empty curves; inputs of different lengths are rejected."""

    precisions, counts, thresholds = precision_count_curve([], [], [0.5])
    assert len(precisions) == len(counts) == len(thresholds) == 0
    with pytest.raises(ValueError, match="different lengths"):
        precision_count_curve([True], [0.5, 0.1], [0.5])


def test_precision_count_delta_curve():
    """Precision and count for given distance thresholds (inclusive)."""

    precisions, counts, deltas = precision_count_delta_curve([0.3, 0.7], [0.1, 0.3, np.inf], [0.0, 0.3, 1.0])
    assert deltas.tolist() == [0.0, 0.3, 1.0]
    assert precisions.tolist() == [0.0, 0.5, 1.0]
    assert counts.tolist() == [0, 2, 2]


def test_precision_count_delta_curve_exact():
    """Without deltas, one point per distinct finite distance."""

    precisions, counts, deltas = precision_count_delta_curve([0.3, 0.7, np.inf], [0.1, 0.3, np.inf])
    assert deltas.tolist() == [0.1, 0.3, 0.7]
    assert precisions.tolist() == pytest.approx([0.0, 1 / 3, 2 / 3])
    assert counts.tolist() == [1, 2, 2]


def test_precision_count_delta_curve_no_candidate():
    """Without kept candidates, precision is nan and count is 0."""

    precisions, counts, _ = precision_count_delta_curve([], [np.inf], [0.5])
    assert math.isnan(precisions[0])
    assert counts.tolist() == [0]


# ReconstructionResult on texts


def test_text_targeted_metrics():
    """Precision only compares a candidate to the targets of its k, Count to all targets;
    the -inf candidate is ignored."""

    result = make_text_result(delta_grid=[0.0, 1.0, 2.0, 4.0])
    assert result.targeted
    assert result.membership == [True, True, False, False, False]
    assert result.metrics == {"Precision": 0.5, "Count": 3, "#Candidates": 4, "#Targets": 4}
    assert result.results["filtered"] == [False, False, False, False, True]
    # C2 is matched against the q targets only, C3 against the p targets only
    assert result.results["matched_target"][:4] == [0, 2, 2, 0]
    assert result.results["min_distance"][:4] == [0.0, 1.0, 4.0, 4.0]


def test_text_untargeted_metrics():
    """Without k columns, every candidate is compared to every target."""

    result = make_text_result(targeted=False)
    assert not result.targeted
    assert result.membership == [True, True, True, False, False]
    assert result.metrics["Precision"] == 0.75
    assert result.metrics["Count"] == 3
    assert result.results["per_k"] == {}


@pytest.mark.parametrize("dataset_with_k", ["reconstructed", "ground_truth"])
def test_text_k_in_one_dataset_only(dataset_with_k, caplog):
    """A k column in only one dataset warns and falls back to an untargeted evaluation."""

    with caplog.at_level(logging.WARNING):
        result = ReconstructionResult(
            ground_truth_dataset=text_dataset(
                TEXT_TARGETS, TEXT_TARGET_K if dataset_with_k == "ground_truth" else None
            ),
            reconstructed_dataset=text_dataset(
                TEXT_CANDIDATES, TEXT_CANDIDATE_K if dataset_with_k == "reconstructed" else None
            ),
            dataloader_builder=text_dataloader_builder,
            distance_fn=hamming_distance,
            threshold=TEXT_THRESHOLD,
            scores=TEXT_SCORES,
        )
    assert "untargeted" in caplog.text
    assert not result.targeted


def test_text_scores_normalization():
    """Retained scores are min-max normalized to [0, 1]; filtered ones are nan; raw scores are kept."""

    result = make_text_result()
    assert result.scores[:4].tolist() == pytest.approx([1.0, 2 / 3, 1 / 3, 0.0])
    assert math.isnan(result.scores[4])
    assert result.results["raw_scores"] == TEXT_SCORES


def test_text_equal_scores_normalized_to_one():
    """If all retained scores are equal, they are normalized to 1."""

    result = make_text_result(targeted=False)
    equal = ReconstructionResult(
        result.ground_truth_dataset,
        result.reconstructed_dataset,
        text_dataloader_builder,
        hamming_distance,
        TEXT_THRESHOLD,
        [2.0, 2.0, 2.0, 2.0, -np.inf],
    )
    assert equal.scores[:4].tolist() == [1.0] * 4


@pytest.mark.parametrize("bad_score", [np.nan, np.inf])
def test_text_invalid_scores(bad_score):
    """nan and +inf scores are rejected."""

    with pytest.raises(ValueError, match="finite"):
        ReconstructionResult(
            text_dataset(TEXT_TARGETS),
            text_dataset(TEXT_CANDIDATES),
            text_dataloader_builder,
            hamming_distance,
            TEXT_THRESHOLD,
            TEXT_SCORES[:4] + [bad_score],
        )


def test_text_scores_length_mismatch():
    """There must be one score per reconstructed sample."""

    with pytest.raises(ValueError, match="scores for"):
        ReconstructionResult(
            text_dataset(TEXT_TARGETS),
            text_dataset(TEXT_CANDIDATES),
            text_dataloader_builder,
            hamming_distance,
            TEXT_THRESHOLD,
            TEXT_SCORES[:3],
        )


def test_text_all_candidates_filtered():
    """If every candidate is filtered out, precision is nan, count is 0 and curves are empty."""

    result = ReconstructionResult(
        text_dataset(TEXT_TARGETS),
        text_dataset(TEXT_CANDIDATES),
        text_dataloader_builder,
        hamming_distance,
        TEXT_THRESHOLD,
        [-np.inf] * len(TEXT_CANDIDATES),
    )
    assert math.isnan(result.metrics["Precision"])
    assert result.metrics["Count"] == 0
    assert result.results["pr_curve_tau"] == []
    assert all(pairs == [] for pairs in result.results["representative_pairs"].values())


def test_text_pr_curve_tau():
    """Precision and count for each normalized score threshold, at fixed distance threshold."""

    curve = make_text_result().results["pr_curve_tau"]
    assert [point["tau"] for point in curve] == pytest.approx([1.0, 2 / 3, 1 / 3, 0.0])
    assert [point["precision"] for point in curve] == pytest.approx([1.0, 1.0, 2 / 3, 0.5])
    assert [point["count"] for point in curve] == [2, 3, 3, 3]


def test_text_pr_curve_tau_at_delta():
    """The tau curve can be recomputed at another distance threshold, with the same semantics."""

    result = make_text_result()
    # At the threshold: the stored curve
    assert result.pr_curve_tau_at_delta(TEXT_THRESHOLD) == result.results["pr_curve_tau"]
    # Below the smallest non-zero distance (0.5): only C0 (distance 0) succeeds, only T0 is matched
    curve = result.pr_curve_tau_at_delta(0.5)
    assert [point["tau"] for point in curve] == pytest.approx([1.0, 2 / 3, 1 / 3, 0.0])
    assert [point["precision"] for point in curve] == pytest.approx([1.0, 0.5, 1 / 3, 0.25])
    assert [point["count"] for point in curve] == [1, 1, 1, 1]


def test_text_pr_curve_tau_at_delta_invalid():
    """A distance threshold must be a finite non-negative value."""

    result = make_text_result()
    for delta in (-0.1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="finite non-negative"):
            result.pr_curve_tau_at_delta(delta)


def test_text_pr_curve_tau_at_delta_per_k():
    """With the masks of a k, the curve at the threshold matches the stored per-k curve."""

    result = make_text_result()
    candidates = np.array([k == "p" for k in TEXT_CANDIDATE_K])
    targets = np.array([k == "p" for k in TEXT_TARGET_K])
    assert (
        result.pr_curve_tau_at_delta(TEXT_THRESHOLD, candidates=candidates, targets=targets)
        == result.results["per_k"]["p"]["pr_curve_tau"]
    )


def test_text_curve_delta():
    """Precision and count for each distance threshold, keeping all retained candidates."""

    curve = make_text_result(delta_grid=[0.0, 1.0, 2.0, 4.0]).results["curve_delta"]
    assert [point["delta"] for point in curve] == [0.0, 1.0, 2.0, 4.0]
    assert [point["precision"] for point in curve] == [0.25, 0.5, 0.5, 1.0]
    assert [point["count"] for point in curve] == [1, 3, 3, 4]


def test_text_default_delta_grid():
    """The default grid spans 0 to twice the threshold and contains the threshold."""

    result = make_text_result()
    assert result.delta_grid[0] == 0.0
    assert result.delta_grid[-1] == 2 * TEXT_THRESHOLD
    assert TEXT_THRESHOLD in result.delta_grid


def test_text_per_k():
    """Metrics per k: precision over the retained candidates of k, count over the targets of k."""

    per_k = make_text_result().results["per_k"]
    scalars = ("precision", "count", "#candidates", "#targets")
    assert {k: {key: values[key] for key in scalars} for k, values in per_k.items()} == {
        "p": {"precision": 0.5, "count": 2, "#candidates": 2, "#targets": 2},
        "q": {"precision": 0.5, "count": 1, "#candidates": 2, "#targets": 2},
    }


def test_text_per_k_curves():
    """Curves per k: precision over the retained candidates of k, count over the targets of k."""

    per_k = make_text_result(delta_grid=[0.0, 1.0, 4.0]).results["per_k"]

    def points(curve, parameter):
        return [(pytest.approx(point[parameter]), point["precision"], point["count"]) for point in curve]

    # p: C0 (score 1, success) and C3 (score 0, failure); T0 and T1 are both matched by C0 (best score 1)
    assert points(per_k["p"]["pr_curve_tau"], "tau") == [(1.0, 1.0, 2), (0.0, 0.5, 2)]
    # q: C1 (score 2/3, success) and C2 (score 1/3, failure); only T2 is matched (by C1)
    assert points(per_k["q"]["pr_curve_tau"], "tau") == [(2 / 3, 1.0, 1), (1 / 3, 0.5, 1)]
    # Distances to the closest eligible target: C0 0, C3 4 (p); C1 1, C2 4 (q)
    # Distances of the targets to their closest retained candidate: T0 0, T1 1 (p); T2 1, T3 4 (q)
    assert points(per_k["p"]["curve_delta"], "delta") == [(0.0, 0.5, 1), (1.0, 0.5, 2), (4.0, 1.0, 2)]
    assert points(per_k["q"]["curve_delta"], "delta") == [(0.0, 0.0, 0), (1.0, 0.5, 1), (4.0, 1.0, 2)]


def test_text_representative_pairs():
    """Pairs are sorted per category and only involve retained candidates."""

    pairs = make_text_result(n_representative_pairs=3).results["representative_pairs"]

    def candidates(category):
        return [pair["reconstructed_index"] for pair in pairs[category]]

    assert candidates("success_closest_to_threshold") == [1, 0]
    assert candidates("success_closest_to_target") == [0, 1]
    assert candidates("failure_closest_to_threshold") == [2, 3]
    assert candidates("around_1.5_threshold") == [1, 0, 2]
    assert pairs["success_closest_to_target"][0] == {
        "reconstructed_index": 0,
        "target_index": 0,
        "distance": 0.0,
        "score": 1.0,
    }
    assert all(4 not in candidates(category) for category in pairs)


def test_text_additional_metrics():
    """Additional metrics receive the success labels and normalized scores of retained candidates."""

    result = make_text_result(metrics={"n": lambda success, scores: (len(success), max(scores))})
    assert result.metrics["n"] == (4, 1.0)
    # The given metrics replace the default ones; Count and the numbers are always computed
    assert "Precision" not in result.metrics
    assert result.metrics["Count"] == 3


def test_text_to_json(tmp_path):
    """The JSON export is valid JSON: non-finite floats are written as null."""

    path = tmp_path / "results.json"
    make_text_result().to_json(str(path), write_results=True)

    def reject(constant):
        raise ValueError(f"Invalid JSON constant {constant}")

    content = json.loads(path.read_text(encoding="utf-8"), parse_constant=reject)
    assert content["metrics"]["Count"] == 3
    assert content["results"]["scores"][4] is None
    assert content["results"]["raw_scores"][4] is None


def test_text_to_csv(tmp_path):
    """The CSV export writes metrics, per-candidate results, curves, per-k metrics and pairs, with their values."""

    result = make_text_result()
    result.to_csv(str(tmp_path / "metrics.csv"), str(tmp_path / "results.csv"))

    def read(name):
        with open(tmp_path / name, encoding="utf-8") as file:
            return list(csv.DictReader(file))

    metrics = {row["Metric"]: row["Value"] for row in read("metrics.csv")}
    assert metrics["Precision"] == "0.5"
    assert metrics["Count"] == "3"

    results = read("results.csv")
    assert [row["k"] for row in results] == TEXT_CANDIDATE_K
    assert [row["Success"] for row in results] == ["True", "True", "False", "False", "False"]
    assert [row["Filtered"] for row in results] == ["False"] * 4 + ["True"]
    assert [row["Matched target"] for row in results[:4]] == ["0", "2", "2", "0"]
    assert [float(row["Min distance"]) for row in results[:4]] == [0.0, 1.0, 4.0, 4.0]

    tau_curve = read("results_pr_curve_tau.csv")
    assert [(float(row["Precision"]), int(row["Count"])) for row in tau_curve] == [
        (1.0, 2),
        (1.0, 3),
        pytest.approx((2 / 3, 3)),
        (0.5, 3),
    ]
    delta_curve = read("results_curve_delta.csv")
    assert len(delta_curve) == len(result.delta_grid)
    assert {float(row["Delta"]): int(row["Count"]) for row in delta_curve}[1.0] == 3

    assert read("results_per_k.csv") == [
        {"k": "p", "Precision": "0.5", "Count": "2", "#Candidates": "2", "#Targets": "2"},
        {"k": "q", "Precision": "0.5", "Count": "1", "#Candidates": "2", "#Targets": "2"},
    ]
    per_k_tau = read("results_per_k_pr_curve_tau.csv")
    assert [(row["k"], float(row["Precision"]), int(row["Count"])) for row in per_k_tau] == [
        ("p", 1.0, 2),
        ("p", 0.5, 2),
        ("q", 1.0, 1),
        ("q", 0.5, 1),
    ]
    per_k_delta = read("results_per_k_curve_delta.csv")
    assert len(per_k_delta) == 2 * len(result.delta_grid)
    assert set(per_k_delta[0]) == {"k", "Delta", "Precision", "Count"}

    pairs = read("results_representative_pairs.csv")
    expected = [
        (category, str(pair["reconstructed_index"]), str(pair["target_index"]))
        for category, category_pairs in result.results["representative_pairs"].items()
        for pair in category_pairs
    ]
    assert expected
    assert [(row["Category"], row["Reconstructed index"], row["Target index"]) for row in pairs] == expected


# ReconstructionResult on images


def test_image_untargeted_metrics():
    """Distances returned as torch tensors are supported; levels 10 and 105 match 0 and 100."""

    result = make_image_result()
    assert result.membership == [True, False, False, True]
    assert result.results["matched_target"] == [0, 1, 2, 1]
    assert result.results["min_distance"] == pytest.approx([10 / 255, 50 / 255, 55 / 255, 5 / 255], abs=1e-6)
    assert result.metrics["Precision"] == 0.5
    assert result.metrics["Count"] == 2
    assert result.scores.tolist() == pytest.approx([1.0, 0.5, 0.0, 0.25])


def test_image_targeted_metrics():
    """Level 105 (k=dark) can no longer match level 100 (k=light) for precision, but still counts."""

    result = make_image_result(targeted=True)
    assert result.membership == [True, False, False, False]
    assert result.metrics["Precision"] == 0.25
    assert result.metrics["Count"] == 2
    scalars = ("precision", "count", "#candidates", "#targets")
    per_k = {k: {key: values[key] for key in scalars} for k, values in result.results["per_k"].items()}
    assert per_k["dark"] == {"precision": 0.5, "count": 1, "#candidates": 2, "#targets": 1}
    assert per_k["light"] == {"precision": 0.0, "count": 1, "#candidates": 2, "#targets": 2}


# Robustness


def test_text_k_integer_ids():
    """k can be integer identifiers (e.g. normalized prompts); per_k keys are their string representation."""

    ids = {"p": 1, "q": 2}
    result = ReconstructionResult(
        text_dataset(TEXT_TARGETS, [ids[k] for k in TEXT_TARGET_K]),  # type: ignore
        text_dataset(TEXT_CANDIDATES, [ids[k] for k in TEXT_CANDIDATE_K]),  # type: ignore
        text_dataloader_builder,
        hamming_distance,
        TEXT_THRESHOLD,
        TEXT_SCORES,
    )
    assert result.metrics == make_text_result().metrics
    assert set(result.results["per_k"]) == {"1", "2"}


def test_text_k_compared_as_strings():
    """k values are compared as strings: integer ids in one dataset match the same ids as strings in the other."""

    result = ReconstructionResult(
        text_dataset(TEXT_TARGETS, [1, 1, 2, 2]),  # type: ignore
        text_dataset(TEXT_CANDIDATES, ["1", "2", "2", "1", "2"]),
        text_dataloader_builder,
        hamming_distance,
        TEXT_THRESHOLD,
        TEXT_SCORES,
    )
    assert result.metrics == make_text_result().metrics
    assert set(result.results["per_k"]) == {"1", "2"}


@pytest.mark.parametrize("target_k", [["p", "p", None, "q"], [0.5, 0.5, float("nan"), 1.5]])
def test_text_missing_k(target_k):
    """Missing k values (None or nan) are rejected."""

    with pytest.raises(ValueError, match="missing values"):
        ReconstructionResult(
            text_dataset(TEXT_TARGETS, target_k),
            text_dataset(TEXT_CANDIDATES, TEXT_CANDIDATE_K),
            text_dataloader_builder,
            hamming_distance,
            TEXT_THRESHOLD,
            TEXT_SCORES,
        )


def test_text_candidate_k_missing_from_targets():
    """A k of the candidates without any target means that the target dataset is wrong."""

    with pytest.raises(ValueError, match="do not appear in the target dataset"):
        ReconstructionResult(
            text_dataset(TEXT_TARGETS, TEXT_TARGET_K),
            text_dataset(TEXT_CANDIDATES, ["p", "q", "q", "r", "q"]),
            text_dataloader_builder,
            hamming_distance,
            TEXT_THRESHOLD,
            TEXT_SCORES,
        )


def test_text_target_k_without_candidates():
    """A k of the targets without any candidate is allowed: its precision is nan."""

    result = ReconstructionResult(
        text_dataset(TEXT_TARGETS, ["p", "p", "q", "r"]),
        text_dataset(TEXT_CANDIDATES, TEXT_CANDIDATE_K),
        text_dataloader_builder,
        hamming_distance,
        TEXT_THRESHOLD,
        TEXT_SCORES,
    )
    assert math.isnan(result.results["per_k"]["r"]["precision"])
    assert result.results["per_k"]["r"]["#targets"] == 1


@pytest.mark.parametrize("batch_size", [1, 2, 3])
def test_nan_distances_are_non_matching(batch_size, caplog):
    """nan distances are treated as inf, with a warning, whatever the batch size."""

    def distance_with_nan(batch1, batch2):
        distances = hamming_distance(batch1, batch2)
        return np.where(np.array(batch2["text"])[None, :] == "abcd", np.nan, distances)

    with caplog.at_level(logging.WARNING):
        result = ReconstructionResult(
            text_dataset(TEXT_TARGETS),
            text_dataset(TEXT_CANDIDATES),
            make_text_dataloader_builder(batch_size),
            distance_with_nan,
            TEXT_THRESHOLD,
            TEXT_SCORES,
        )
    assert "nan" in caplog.text
    # Without T0, C0 still matches T1 (distance 1) and C2 matches T1 (distance 1)
    assert result.membership == [True, True, True, False, False]
    assert result.results["matched_target"][:3] == [1, 2, 1]
    assert result.metrics["Count"] == 2


@pytest.mark.parametrize("batch_size", [1, 3, 10])
def test_results_do_not_depend_on_batch_size(batch_size):
    """Metrics and curves are the same whatever the batch size."""

    result = ReconstructionResult(
        text_dataset(TEXT_TARGETS, TEXT_TARGET_K),
        text_dataset(TEXT_CANDIDATES, TEXT_CANDIDATE_K),
        make_text_dataloader_builder(batch_size),
        hamming_distance,
        TEXT_THRESHOLD,
        TEXT_SCORES,
    )
    reference = make_text_result()
    assert result.metrics == reference.metrics
    # Serialized, since nan != nan
    assert json.dumps(result.results) == json.dumps(reference.results)


@pytest.mark.parametrize(
    ("loader_kwargs", "match"),
    [({"drop_last": True, "batch_size": 3}, "drop_last"), ({"shuffle": True}, "shuffle")],
)
def test_non_deterministic_dataloader(loader_kwargs, match):
    """PyTorch dataloaders that drop or shuffle samples are rejected."""

    with pytest.raises(ValueError, match=match):
        ReconstructionResult(
            text_dataset(TEXT_TARGETS),
            text_dataset(TEXT_CANDIDATES),
            make_text_dataloader_builder(**loader_kwargs),
            hamming_distance,
            TEXT_THRESHOLD,
            TEXT_SCORES,
        )


def test_dataloader_yielding_wrong_number_of_samples():
    """Non-PyTorch dataloaders are checked by counting the samples they yield."""

    def batches(dataset, drop):
        texts = list(dataset.ds["text"])
        texts = texts[:-1] if drop else texts
        return [{"text": texts[i : i + 2]} for i in range(0, len(texts), 2)]

    with pytest.raises(ValueError, match="reconstructed dataloader yields 4 samples instead of 5"):
        ReconstructionResult(
            text_dataset(TEXT_TARGETS),
            text_dataset(TEXT_CANDIDATES),
            lambda dataset: batches(dataset, drop=len(dataset) == len(TEXT_CANDIDATES)),
            hamming_distance,
            TEXT_THRESHOLD,
            TEXT_SCORES,
        )
    with pytest.raises(ValueError, match="target dataloader yields 3 samples instead of 4"):
        ReconstructionResult(
            text_dataset(TEXT_TARGETS),
            text_dataset(TEXT_CANDIDATES),
            lambda dataset: batches(dataset, drop=len(dataset) == len(TEXT_TARGETS)),
            hamming_distance,
            TEXT_THRESHOLD,
            TEXT_SCORES,
        )
    with pytest.raises(ValueError, match="more samples than the datasets contain"):
        ReconstructionResult(
            text_dataset(TEXT_TARGETS),
            text_dataset(TEXT_CANDIDATES),
            lambda dataset: batches(dataset, drop=False) * 2,
            hamming_distance,
            TEXT_THRESHOLD,
            TEXT_SCORES,
        )


def test_curve_delta_at_threshold_matches_metrics():
    """At delta = threshold and tau = 0, the delta curve gives the headline Precision and Count."""

    result = make_text_result()
    point = next(point for point in result.results["curve_delta"] if point["delta"] == TEXT_THRESHOLD)
    assert point["precision"] == result.metrics["Precision"]
    assert point["count"] == result.metrics["Count"]


def test_pr_curve_tau_keeps_all_points():
    """The tau curve of the results keeps one point per distinct score (only the report subsamples it)."""

    n = 50
    texts = [f"{i:04d}" for i in range(n)]
    result = ReconstructionResult(
        text_dataset(texts), text_dataset(texts), text_dataloader_builder, hamming_distance, 0.0, np.linspace(0, 1, n)
    )
    assert len(result.results["pr_curve_tau"]) == n


def test_to_json_with_nan_metrics(tmp_path):
    """The JSON export stays valid when metrics are nan (e.g. every candidate filtered out)."""

    result = ReconstructionResult(
        text_dataset(TEXT_TARGETS),
        text_dataset(TEXT_CANDIDATES),
        text_dataloader_builder,
        hamming_distance,
        TEXT_THRESHOLD,
        [-np.inf] * len(TEXT_CANDIDATES),
    )

    def reject(constant):
        raise ValueError(f"Invalid JSON constant {constant}")

    for write_results in (False, True):
        path = tmp_path / f"results_{write_results}.json"
        result.to_json(str(path), write_results=write_results)
        content = json.loads(path.read_text(encoding="utf-8"), parse_constant=reject)
        metrics = content["metrics"] if write_results else content
        assert metrics["Precision"] is None


@pytest.mark.parametrize("file_name", ["results", "results.csv", "results.txt"])
def test_to_csv_sibling_paths(tmp_path, file_name):
    """Sibling CSV files are named after the stem of the results file, in the same directory
    (also when the directory name contains a dot or the file has no extension)."""

    directory = tmp_path / "out.d"
    directory.mkdir()
    make_text_result().to_csv(str(directory / "metrics.csv"), str(directory / file_name))

    extension = file_name.partition(".")[2] or "csv"
    for suffix in (
        "pr_curve_tau",
        "curve_delta",
        "per_k",
        "per_k_pr_curve_tau",
        "per_k_curve_delta",
        "representative_pairs",
    ):
        assert (directory / f"results_{suffix}.{extension}").is_file()


def test_str_with_non_numeric_metric():
    """Printing a result with a non-numeric metric does not fail."""

    result = make_text_result(metrics=DEFAULT_METRICS | {"pair": lambda success, scores: (1, 2)})
    assert "pair\t(1, 2)" in str(result)
    assert "Precision\t0.500" in str(result)


def test_results_describe_their_parameters(tmp_path):
    """Results (and the JSON export) record the thresholds, the mode and the k of each candidate."""

    result = make_text_result()
    assert result.results["parameters"] == {"threshold": TEXT_THRESHOLD, "targeted": True, "k_column": "k"}
    assert result.results["k"] == TEXT_CANDIDATE_K

    untargeted = make_text_result(targeted=False)
    assert untargeted.results["parameters"]["targeted"] is False
    assert untargeted.results["parameters"]["k_column"] is None
    assert untargeted.results["k"] == [None] * len(TEXT_CANDIDATES)

    path = tmp_path / "results.json"
    result.to_json(str(path), write_results=True)
    content = json.loads(path.read_text(encoding="utf-8"))
    assert content["results"]["parameters"]["threshold"] == TEXT_THRESHOLD
    assert content["results"]["k"] == TEXT_CANDIDATE_K


def test_float32_distance_at_threshold():
    """A float32 distance equal to the threshold in float32 (e.g. float32(0.1) > 0.1) is a match."""

    def scaled_distance(dtype):
        def distance(batch1, batch2):
            return torch.tensor(hamming_distance(batch1, batch2) / 10, dtype=dtype)

        return distance

    def build(dtype):
        return ReconstructionResult(
            text_dataset(TEXT_TARGETS, TEXT_TARGET_K),
            text_dataset(TEXT_CANDIDATES, TEXT_CANDIDATE_K),
            text_dataloader_builder,
            scaled_distance(dtype),
            0.1,
            TEXT_SCORES,
            delta_grid=[0.0, 0.1, 0.2],
        )

    reference = build(torch.float64)
    for dtype in (torch.float32, torch.float16):
        result = build(dtype)
        assert result.membership == reference.membership == [True, True, False, False, False]
        assert result.metrics == reference.metrics
        assert result.results["curve_delta"] == reference.results["curve_delta"]
        assert [point["delta"] for point in result.results["curve_delta"]] == [0.0, 0.1, 0.2]
    # bfloat16 is not supported by numpy: distances are converted to (and thresholds compared in) float32
    assert build(torch.bfloat16).metrics["#Candidates"] == 4


@pytest.mark.parametrize("dataset_format", ["torch", "numpy"])
def test_k_in_formatted_datasets(dataset_format):
    """Integer k ids are read correctly from datasets formatted as torch tensors or numpy arrays."""

    ids = {"p": 1, "q": 2}

    def formatted(texts, k):
        ds = datasets.Dataset.from_dict({"text": texts, "k": [ids[value] for value in k], "membership": [0] * len(k)})
        return PanameDataset(ds.with_format(dataset_format))

    result = ReconstructionResult(
        formatted(TEXT_TARGETS, TEXT_TARGET_K),
        formatted(TEXT_CANDIDATES, TEXT_CANDIDATE_K),
        text_dataloader_builder,
        hamming_distance,
        TEXT_THRESHOLD,
        TEXT_SCORES,
    )
    assert result.targeted
    assert result.metrics == make_text_result().metrics
    assert result.results["k"] == [str(ids[k]) for k in TEXT_CANDIDATE_K]


def test_different_batch_sizes_between_dataloaders():
    """Candidates and targets may be batched differently."""

    def build(dataset):
        batch_size = 3 if len(dataset) == len(TEXT_CANDIDATES) else 1
        return make_text_dataloader_builder(batch_size)(dataset)

    result = ReconstructionResult(
        text_dataset(TEXT_TARGETS, TEXT_TARGET_K),
        text_dataset(TEXT_CANDIDATES, TEXT_CANDIDATE_K),
        build,
        hamming_distance,
        TEXT_THRESHOLD,
        TEXT_SCORES,
    )
    assert json.dumps(result.results) == json.dumps(make_text_result().results)


def test_single_use_target_dataloader():
    """A target dataloader that can only be iterated once (e.g. a generator) is rejected."""

    def generator_builder(dataset):
        texts = list(dataset.ds["text"])
        return ({"text": texts[i : i + 2]} for i in range(0, len(texts), 2))

    with pytest.raises(ValueError, match="re-iterable"):
        ReconstructionResult(
            text_dataset(TEXT_TARGETS),
            text_dataset(TEXT_CANDIDATES),
            generator_builder,
            hamming_distance,
            TEXT_THRESHOLD,
            TEXT_SCORES,
        )


def test_default_and_custom_metrics():
    """metrics=None computes DEFAULT_METRICS; metrics={} computes only Count and the numbers of samples."""

    assert list(make_text_result().metrics) == ["Precision", "Count", "#Candidates", "#Targets"]
    assert make_text_result(metrics={}).metrics == {"Count": 3, "#Candidates": 4, "#Targets": 4}


def test_success_and_membership_alias():
    """success holds the success labels; membership is an alias kept for backward compatibility."""

    result = make_text_result()
    assert result.success == result.membership == result.results["success"] == [True, True, False, False, False]
    assert "membership" not in result.results


@pytest.mark.parametrize(
    ("function", "arguments"),
    [
        (reconstruction_precision, ([True, False], [0.5, np.nan], 0.5)),
        (reconstruction_count, ([0.5, np.nan],)),
        (precision_count_curve, ([True], [0.5], [np.nan])),
        (precision_count_delta_curve, ([0.1, np.nan], [0.1])),
    ],
)
def test_reconstruction_metrics_reject_nan(function, arguments):
    """Scores, best scores and distances given to the reconstruction metrics must not be nan."""

    with pytest.raises(ValueError, match="should not contain nan"):
        function(*arguments)


def test_reconstruction_precision_checks_lengths_without_tau():
    """Lengths are checked even without a score threshold."""

    with pytest.raises(ValueError, match="different lengths"):
        reconstruction_precision([True, False], [0.5])


def test_text_pr_curves_tau_at_deltas():
    """The curves at several distance thresholds equal the curves computed one threshold at a time."""

    result = make_text_result()
    deltas = [0.0, 0.5, TEXT_THRESHOLD, 4.0]
    curves = result.pr_curves_tau_at_deltas(deltas)
    assert curves == [result.pr_curve_tau_at_delta(delta) for delta in deltas]
    assert curves[2] == result.results["pr_curve_tau"]


def test_pr_curves_tau_at_deltas_single_pass():
    """All the distance thresholds are computed in a single additional pass over the distances (none if they all
    equal the threshold of the result)."""

    calls = 0

    def counting_distance(batch1, batch2):
        nonlocal calls
        calls += 1
        return hamming_distance(batch1, batch2)

    result = ReconstructionResult(
        text_dataset(TEXT_TARGETS, TEXT_TARGET_K),
        text_dataset(TEXT_CANDIDATES, TEXT_CANDIDATE_K),
        text_dataloader_builder,
        counting_distance,
        TEXT_THRESHOLD,
        TEXT_SCORES,
    )
    calls_per_pass = calls
    result.pr_curves_tau_at_deltas([0.0, 0.5, 2.0, 4.0])
    assert calls == 2 * calls_per_pass
    result.pr_curves_tau_at_deltas([TEXT_THRESHOLD, TEXT_THRESHOLD])
    assert calls == 2 * calls_per_pass
