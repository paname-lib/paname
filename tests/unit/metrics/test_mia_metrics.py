# SPDX-FileCopyrightText: 2026 PANAME Consortium (ANSSI, CNIL, Inria and PEReN)
#
# SPDX-License-Identifier: MIT

import csv
import json
import logging
import math

import numpy as np
import pytest

from paname.metrics.metrics import average_precision, roc_auc, tpr_at_fpr
from paname.metrics.mia import MIAResult, build_mia_metrics


METRICS = {
    "AUC": roc_auc,
    "TPR@20%": lambda labels, predictions: tpr_at_fpr(labels, predictions, fpr=0.2, random_state=0),
    "AP": lambda labels, predictions: average_precision(labels, predictions, random_state=0),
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


def test_build_mia_metrics_default():
    """build_mia_metrics() gives the AUC and the TPR at each default FPR, with the expected names"""

    assert set(build_mia_metrics()) == {"AUC", "TPR@1%", "TPR@0.01%"}


def test_build_mia_metrics_custom_fprs():
    """One TPR metric per given FPR, named after the FPR in percent"""

    assert set(build_mia_metrics([0.05, 2e-3])) == {"AUC", "TPR@5%", "TPR@0.2%"}
    metrics = build_mia_metrics([0.05, 0.01])
    labels = [True] * 10 + [False] * 300  # 300 non-members >= 1/fpr of both FPRs
    predictions = list(range(310))
    for metric in (metrics["TPR@5%"], metrics["TPR@1%"]):
        tpr, std_error, p_value = metric(labels, predictions)
        assert all(math.isfinite(value) for value in (tpr, std_error, p_value))


@pytest.mark.parametrize("fprs", [[0], [1], [1.2], [-0.1], [float("nan")]])
def test_build_mia_metrics_invalid_fprs(fprs):
    """A FPR outside (0, 1) is rejected"""

    with pytest.raises(ValueError, match="strictly between 0 and 1"):
        build_mia_metrics(fprs)


def test_build_mia_metrics_duplicate_names():
    """Two FPRs giving the same metric name are rejected"""

    with pytest.raises(ValueError, match="distinct metric names"):
        build_mia_metrics([0.01, 1e-2])


# Metric functions


def test_roc_auc(mia_labels_predictions):
    """Check constant behavior of roc_auc for dummy inputs"""

    labels, predictions = mia_labels_predictions
    auc, auc_se, auc_pval = roc_auc(labels, predictions)
    assert pytest.approx(0.68, abs=1e-4) == auc
    assert pytest.approx(0.1767, abs=1e-4) == auc_se
    assert pytest.approx(0.2103, abs=1e-4) == auc_pval


def test_tpr_at_fpr(mia_labels_predictions):
    """Check constant behavior of tpr_at_fpr for dummy inputs"""

    labels, predictions = mia_labels_predictions
    for fpr, tpr, se, pval in zip(
        [0.2, 0.4, 0.8], [0.6, 0.8, 1.0], [0.3255, 0.2935, 0.1919], [0.1095, 0.0864, 0.1486], strict=True
    ):
        _tpr, _se, _pval = tpr_at_fpr(labels, predictions, fpr=fpr, random_state=0)
        assert pytest.approx(tpr, abs=1e-4) == _tpr
        assert pytest.approx(se, abs=1e-4) == _se
        assert pytest.approx(pval, abs=1e-4) == _pval


def test_tpr_at_fpr_not_measurable(caplog):
    """Below 1/n_non_members, the requested FPR cannot be measured: NaN is returned and a warning is logged"""

    labels = [False, True, False, False, True, True]  # 3 non-members: the smallest measurable FPR is 1/3
    predictions = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    with caplog.at_level(logging.WARNING):
        tpr, std_error, p_value = tpr_at_fpr(labels, predictions, fpr=0.2, random_state=0)
    assert "is not measurable" in caplog.text
    assert all(math.isnan(value) for value in (tpr, std_error, p_value))


def test_tpr_at_fpr_imprecise_zone_warns(caplog):
    """Below 10/fpr non-members, the value is still returned but a warning is logged"""

    labels = [True] * 50 + [False] * 500  # 500 non-members: 1/fpr = 100 <= 500 < 10/fpr = 1000
    predictions = list(range(1, 551))
    with caplog.at_level(logging.WARNING):
        tpr, std_error, p_value = tpr_at_fpr(labels, predictions, fpr=1e-2, random_state=0, n_bootstrap=50)
    assert "fewer than the recommended" in caplog.text
    assert all(math.isfinite(value) for value in (tpr, std_error, p_value))


def test_tpr_at_fpr_no_warning_with_enough_non_members(caplog):
    """At least 10/fpr non-members: no warning is logged"""

    labels = [True] * 10 + [False] * 1000
    predictions = list(range(1, 1011))
    with caplog.at_level(logging.WARNING):
        tpr_at_fpr(labels, predictions, fpr=1e-2, random_state=0, n_bootstrap=50)
    assert not caplog.records


def test_default_metrics_unmeasurable_tpr(caplog):
    """With fewer than 1/FPR non-members, the default TPR metrics are NaN; the AUC is not affected"""

    labels = [False, True, False, False, True, False, True, True, False, True]  # 5 non-members
    predictions = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    with caplog.at_level(logging.WARNING):
        result = MIAResult(labels, predictions)
    assert "is not measurable" in caplog.text
    assert math.isnan(result.metrics["TPR@1%"])
    assert math.isnan(result.metrics["TPR@0.01%"])
    assert math.isnan(result.standard_errors["TPR@0.01%"])
    assert math.isnan(result.p_values["TPR@0.01%"])
    assert not math.isnan(result.metrics["AUC"])


def test_mia_result_tpr_fprs():
    """tpr_fprs selects the FPRs of the TPR metrics computed by default"""

    labels = [True] * 10 + [False] * 300
    predictions = list(range(310))
    result = MIAResult(labels, predictions, tpr_fprs=[0.05])
    assert set(result.metrics) == {"AUC", "TPR@5%"}
    assert math.isfinite(result.metrics["TPR@5%"])


def test_mia_result_reuses_materialized_iterators():
    """One-shot iterators remain available to every metric."""
    result = MIAResult(
        iter([False, True]),
        iter([0.0, 1.0]),
        metrics={"AUC": roc_auc, "AUC_again": roc_auc},
    )
    assert result.metrics == {"AUC": 1.0, "AUC_again": 1.0}


def test_mia_result_metrics_and_tpr_fprs_conflict():
    """Providing both metrics and tpr_fprs is ambiguous and rejected"""

    labels = [True] * 10 + [False] * 300
    predictions = list(range(310))
    with pytest.raises(ValueError, match="not both"):
        MIAResult(labels, predictions, metrics={"AUC": roc_auc}, tpr_fprs=[0.05])


def test_average_precision(mia_labels_predictions):
    """Check constant behavior of average_precision for dummy inputs"""

    labels, predictions = mia_labels_predictions
    ap, se, pval = average_precision(labels, predictions, random_state=0)
    assert pytest.approx(0.7277, abs=1e-4) == ap
    assert pytest.approx(0.1847, abs=1e-4) == se
    assert pytest.approx(0.1088, abs=1e-4) == pval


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
    for metric, value, std_error, p_value in reader:
        _value, _std_error, _p_value = METRICS[metric](labels, predictions)
        assert pytest.approx(_value, abs=1e-4) == float(value)
        assert pytest.approx(_std_error, abs=1e-4) == float(std_error)
        assert pytest.approx(_p_value, abs=1e-4) == float(p_value)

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
    for metric, value, std_error, p_value in reader:
        _value, _std_error, _p_value = METRICS[metric](labels, predictions)
        assert pytest.approx(_value, abs=1e-4) == float(value)
        assert pytest.approx(_std_error, abs=1e-4) == float(std_error)
        assert pytest.approx(_p_value, abs=1e-4) == float(p_value)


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
    std_errors = content_dict["standard_errors"]
    p_values = content_dict["p_values"]
    for metric, value in metrics.items():
        _value, _std_error, _p_value = METRICS[metric](labels, predictions)
        assert pytest.approx(_value, abs=1e-4) == float(value)
        assert pytest.approx(_std_error, abs=1e-4) == float(std_errors[metric])
        assert pytest.approx(_p_value, abs=1e-4) == float(p_values[metric])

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
    metrics = content_dict["metrics"]
    std_errors = content_dict["standard_errors"]
    p_values = content_dict["p_values"]
    for metric, value in metrics.items():
        _value, _std_error, _p_value = METRICS[metric](labels, predictions)
        assert pytest.approx(_value, abs=1e-4) == float(value)
        assert pytest.approx(_std_error, abs=1e-4) == float(std_errors[metric])
        assert pytest.approx(_p_value, abs=1e-4) == float(p_values[metric])


@pytest.mark.parametrize(
    "score_dtype",
    [np.float64, np.float32],
    ids=["float64", "float32"],
)
def test_to_json_handles_numpy_scalars(tmp_path, score_dtype):
    """to_json(write_results=True) accepts numpy labels and float32/float64 scores"""
    labels = np.array([False, True, False])
    scores = np.array([0.0, 0.5, 1.0], dtype=score_dtype)
    result = MIAResult(labels, scores, tpr_fprs=[])

    file_path = tmp_path / "results.json"
    result.to_json(str(file_path), write_results=True)

    content_dict = json.loads(file_path.read_text())
    results = content_dict["results"]

    # Scores are exported without altering their numerical value
    assert results["mia_scores"] == scores.astype(float).tolist()
    assert all(isinstance(v, float) for v in results["mia_scores"])

    # Labels are exports as booleans
    assert results["membership"] == labels.tolist()
    assert all(isinstance(v, bool) for v in results["membership"])
