# SPDX-FileCopyrightText: 2026 PANAME Consortium (ANSSI, CNIL, Inria and PEReN)
#
# SPDX-License-Identifier: MIT

import numpy as np
import pandas as pd

from paname.metrics.base import ExtractionTechniqueResults


class _DummyResults(ExtractionTechniqueResults):
    def _json_preprocessed_results(self) -> dict:
        return {}

    def _write_results_to_csv(self, file_path: str = "results.csv"):
        pass


def test_to_pandas_metrics_only():
    results = _DummyResults()
    results.metrics = {"accuracy": 0.9, "precision": 0.8}

    df = results.to_pandas()

    assert isinstance(df, pd.DataFrame)
    assert list(df.columns) == ["Metric", "Value", "Std. error", "p-value"]
    assert list(df["Metric"]) == ["accuracy", "precision"]
    assert list(df["Value"]) == [0.9, 0.8]
    assert df["Std. error"].isna().all()
    assert df["p-value"].isna().all()


def test_to_pandas_with_standard_errors_and_p_values():
    results = _DummyResults()
    results.metrics = {"accuracy": 0.9, "precision": 0.8}
    results.standard_errors = {"accuracy": 0.05, "precision": 0.04}
    results.p_values = {"accuracy": 0.01, "precision": 0.02}

    df = results.to_pandas()

    assert isinstance(df, pd.DataFrame)
    assert list(df.columns) == ["Metric", "Value", "Std. error", "p-value"]
    assert list(df["Metric"]) == ["accuracy", "precision"]
    assert list(df["Value"]) == [0.9, 0.8]
    assert list(df["Std. error"]) == [0.05, 0.04]
    assert list(df["p-value"]) == [0.01, 0.02]


def test_to_pandas_with_mixed_standard_errors_and_p_values():
    results = _DummyResults()
    results.metrics = {"accuracy": 0.9, "precision": 0.8}
    results.standard_errors = {"accuracy": 0.05}
    results.p_values = {"precision": 0.02}

    df = results.to_pandas()

    assert isinstance(df, pd.DataFrame)
    assert list(df.columns) == ["Metric", "Value", "Std. error", "p-value"]
    assert list(df["Metric"]) == ["accuracy", "precision"]
    assert list(df["Value"]) == [0.9, 0.8]
    assert np.array_equal(list(df["Std. error"]), [0.05, np.nan], equal_nan=True)
    assert np.array_equal(list(df["p-value"]), [np.nan, 0.02], equal_nan=True)


def test_to_pandas_empty():
    results = _DummyResults()

    df = results.to_pandas()

    assert isinstance(df, pd.DataFrame)
    assert df.empty
    assert list(df.columns) == ["Metric", "Value", "Std. error", "p-value"]
