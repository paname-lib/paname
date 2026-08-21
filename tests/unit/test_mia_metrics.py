# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

import csv
import json

import numpy as np
import pytest

from paname.metrics.metrics import average_precision, roc_auc, tpr_at_fpr
from paname.metrics.mia import MIAResult


METRICS = {
    "AUC": roc_auc,
    "TPR@20%": lambda labels, predictions: tpr_at_fpr(labels, predictions, fpr=0.2),
    "AP": average_precision,
}


@pytest.fixture(name="mia_labels_predictions")
def fixture_mia_labels_predictions():
    labels = [0, 1, 0, 0, 1, 0, 1, 1, 0, 1]
    predictions = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    return labels, predictions


def test_default_metrics(mia_labels_predictions):
    """Check that creating an MIAResult with the default metrics works"""

    labels, predictions = mia_labels_predictions
    result = MIAResult(labels, predictions)
    print(result)


# Metric functions


def test_roc_auc(mia_labels_predictions):
    """Check constant behavior of roc_auc for dummy inputs"""

    labels, predictions = mia_labels_predictions
    assert pytest.approx(0.68, abs=1e-4) == roc_auc(labels, predictions)


def test_tpr_at_fpr(mia_labels_predictions):
    """Check constant behavior of tpr_at_fpr for dummy inputs"""

    labels, predictions = mia_labels_predictions
    assert pytest.approx(0.6, abs=1e-4) == tpr_at_fpr(labels, predictions, fpr=0.2)
    assert pytest.approx(0.8, abs=1e-4) == tpr_at_fpr(labels, predictions, fpr=0.4)
    assert pytest.approx(1.0, abs=1e-4) == tpr_at_fpr(labels, predictions, fpr=0.8)


def test_average_precision(mia_labels_predictions):
    """Check constant behavior of average_precision for dummy inputs"""

    labels, predictions = mia_labels_predictions
    assert pytest.approx(0.7277, abs=1e-4) == average_precision(labels, predictions)


# I/O operations


def test_to_csv(tmp_path, mia_labels_predictions):
    """Check that writing MIA metrics and results to a CSV file works as intended"""

    labels, predictions = mia_labels_predictions
    result = MIAResult(labels, predictions, metrics=METRICS)
    file_path_results = tmp_path / "results.csv"
    file_path_metrics = tmp_path / "metrics.csv"
    result.to_csv(file_path_metrics=str(file_path_metrics), file_path_results=str(file_path_results))

    # Check that metrics can be recovered
    content = file_path_metrics.read_text().split("\n")[1:-1]
    reader = csv.reader(content)
    for metric, value in reader:
        true_value = METRICS[metric](labels, predictions)
        assert pytest.approx(true_value, abs=1e-4) == float(value)

    # Check that results can be recovered
    content = file_path_results.read_text().split("\n")[1:-1]
    reader = csv.reader(content)
    saved_labels, saved_predictions = zip(*[(label, prediction) for prediction, label in reader], strict=True)
    for original, saved in zip([labels, predictions], [saved_labels, saved_predictions], strict=True):
        assert len(original) == len(saved)
        for val_original, val_saved in zip(original, saved, strict=True):
            assert pytest.approx(val_original, abs=1e-4) == float(val_saved)


def test_to_csv_metrics_only(tmp_path, mia_labels_predictions):
    """Check that writing only MIA metrics to a CSV file works as intended"""

    labels, predictions = mia_labels_predictions
    result = MIAResult(labels, predictions, metrics=METRICS)
    file_path = tmp_path / "results.csv"
    result.to_csv(file_path_metrics=str(file_path))
    content = file_path.read_text().split("\n")[1:-1]
    reader = csv.reader(content)
    for metric, value in reader:
        true_value = METRICS[metric](labels, predictions)
        assert pytest.approx(true_value, abs=1e-4) == float(value)


def test_to_json(tmp_path, mia_labels_predictions):
    """Check that writing MIA metrics and results to a JSON file works as intended"""

    labels, predictions = mia_labels_predictions
    result = MIAResult(labels, predictions, metrics=METRICS)
    file_path = tmp_path / "results.json"
    result.to_json(str(file_path), write_results=True)

    content = file_path.read_text()
    content_dict = json.loads(content)

    # Check that metrics can be recovered
    metrics = content_dict["metrics"]
    for metric, value in metrics.items():
        true_value = METRICS[metric](labels, predictions)
        assert pytest.approx(true_value, abs=1e-4) == float(value)

    # Check that results can be recovered
    results = content_dict["results"]
    for key, original in zip(["membership", "mia_scores"], [labels, predictions], strict=True):
        assert len(original) == len(results[key])
        for val_original, val_saved in zip(original, results[key], strict=True):
            assert pytest.approx(val_original, abs=1e-4) == float(val_saved)


def test_to_json_metrics_only(tmp_path, mia_labels_predictions):
    """Check that writing only MIA metrics to a JSON file works as intended"""

    labels, predictions = mia_labels_predictions
    result = MIAResult(labels, predictions, metrics=METRICS)
    file_path = tmp_path / "results.json"
    result.to_json(str(file_path))
    content = file_path.read_text()
    content_dict = json.loads(content)
    for metric, value in content_dict.items():
        true_value = METRICS[metric](labels, predictions)
        assert pytest.approx(true_value, abs=1e-4) == float(value)


# Large-dataset behavior (issue 192, points 2 & 3)


def test_miar_result_keeps_arrays_not_lists(mia_labels_predictions):
    """Results must be stored as NumPy arrays (bounded memory), never Python lists."""

    labels, predictions = mia_labels_predictions
    result = MIAResult(labels, predictions)
    assert isinstance(result.results["mia_scores"], np.ndarray)
    assert isinstance(result.results["membership"], np.ndarray)
    assert len(result.results["mia_scores"]) == len(predictions)
    assert len(result.results["membership"]) == len(labels)


def test_miar_result_full_metrics_below_threshold(mia_labels_predictions):
    """Below the subsample threshold, metrics are computed on the full data."""

    labels, predictions = mia_labels_predictions
    result = MIAResult(labels, predictions)
    assert result.metrics["AUC"] == pytest.approx(roc_auc(labels, predictions), abs=1e-6)
    assert result.metrics["TPR@1%"] == pytest.approx(tpr_at_fpr(labels, predictions, fpr=1e-2), abs=1e-6)


def test_miar_result_subsamples_metrics_above_threshold():
    """Above the threshold, metrics use a fixed random subsample but results keep all samples."""

    n = 100_000
    rng = np.random.default_rng(42)
    scores = rng.random(n)
    membership = (scores > np.quantile(scores, 0.4)).astype(int)

    full = MIAResult(membership, scores, max_metric_samples=10**9)
    sub = MIAResult(membership, scores, max_metric_samples=10_000)

    # All scores/labels are retained in results (metrics are subsampled, not the data).
    assert len(sub.results["mia_scores"]) == n
    assert len(sub.results["membership"]) == n
    # The subsampled AUC stays close to the full-data AUC.
    assert sub.metrics["AUC"] == pytest.approx(full.metrics["AUC"], abs=0.02)
    # Reproducible with a fixed seed.
    sub_same_seed = MIAResult(membership, scores, max_metric_samples=10_000, metric_seed=0)
    assert sub.metrics["AUC"] == sub_same_seed.metrics["AUC"]
    # A different seed still yields a valid (close) estimate.
    sub_other_seed = MIAResult(membership, scores, max_metric_samples=10_000, metric_seed=123)
    assert sub_other_seed.metrics["AUC"] == pytest.approx(full.metrics["AUC"], abs=0.02)
