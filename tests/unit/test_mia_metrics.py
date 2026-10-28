# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

import csv
import json

import pytest

from paname.metrics.metrics import average_precision, roc_auc, tpr_at_fpr
from paname.metrics.mia import MIAResult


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
