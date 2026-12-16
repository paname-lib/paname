# SPDX-FileCopyrightText: 2026 PANAME Consortium (ANSSI, CNIL, Inria and PEReN)
#
# SPDX-License-Identifier: MIT

"""Base classes for handling performance metrics."""

import csv
import json
import numbers
import pandas as pd
from abc import ABC, abstractmethod
from typing import Self


class ExtractionTechniqueResults(ABC):
    """Abstract class handling the computation, storing, and export of extraction technique
    results and performance metrics.

    Attributes
    ----------
    metrics : dict
        Performance metrics, stored as a metric_name -> metric_value map.
    standard_errors : dict
        Standard errors of the metrics, stored as a metric_name -> metric_standard_error map.
    p_values : dict
        P-values of significance tests for the metrics, stored as a metric_name -> metric_p_value map.
    results : dict
        Raw extraction technique results.
    """

    def __init__(self: Self):
        self.metrics = {}
        self.standard_errors = {}
        self.p_values = {}
        self.results = {}

    def to_csv(self: Self, file_path_metrics: str = "metrics.csv", file_path_results: str | None = None):
        """Writes computed metrics and (optionally) the raw results to separate CSV-formatted
        files.

        Parameters
        ----------
        file_path_metrics : str, default=``"metrics.csv"``
            Path to the output file for performance metrics.
        file_path_results : str, default=None
            Path to the output file for the raw results.
            If set to ``None``, then the raw results are not exported.
        """

        # Write metrics
        fieldnames = ["Metric", "Value"]
        if self.standard_errors:
            fieldnames.append("Std. error")
        if self.p_values:
            fieldnames.append("p-value")
        with open(file_path_metrics, "w", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=fieldnames)
            writer.writeheader()
            for name, value in self.metrics.items():
                row = {"Metric": name, "Value": value}
                if self.standard_errors:
                    row["Std. error"] = self.standard_errors[name]
                if self.p_values:
                    row["p-value"] = self.p_values[name]
                writer.writerow(row)

        # Write raw results
        if file_path_results:
            self._write_results_to_csv(file_path=file_path_results)
    def to_pandas(self: Self) -> pd.DataFrame:
        """Returns computed performance metrics as a pandas DataFrame.

        Returns
        -------
        df : pandas.DataFrame
            DataFrame containing ``Metric``, ``Value``, and (when available)
            ``Std. error`` and ``p-value`` columns.
        """
        fieldnames = ["Metric", "Value"]
        if self.standard_errors:
            fieldnames.append("Std. error")
        if self.p_values:
            fieldnames.append("p-value")

        rows = []
        for name, value in self.metrics.items():
            row = {"Metric": name, "Value": value}
            if self.standard_errors:
                row["Std. error"] = self.standard_errors[name]
            if self.p_values:
                row["p-value"] = self.p_values[name]
            rows.append(row)

        return pd.DataFrame(rows, columns=fieldnames)
        
    def to_json(self: Self, file_path: str = "results.json", write_results: bool = False):
        """Writes the computed metrics and (optionally) the raw results to a JSON-formatted file.

        Parameters
        ----------
        file_path : str, default=``"results.json"``
            Path to the output file.
        write_results : bool, default=False
            If true, the raw results are included in the output file.
            Otherwise, only the performance metrics are exported.
        """

        to_write = {"metrics": self.metrics}
        if self.standard_errors:
            to_write["standard_errors"] = self.standard_errors
        if self.p_values:
            to_write["p_values"] = self.p_values
        if write_results:
            to_write["results"] = self._json_preprocessed_results()
        with open(file_path, "w", encoding="utf-8") as file:
            file.write(json.dumps(to_write))

    @abstractmethod
    def _json_preprocessed_results(self: Self) -> dict:
        """Returns the raw results as a JSON-serializable dictionary.

        Returns
        -------
        json_preprocessed_results : dict
            Raw extraction technique results represented using JSON-serializable types.
        """
        ...

    @abstractmethod
    def _write_results_to_csv(self: Self, file_path: str = "results.csv"):
        """Writes the raw results to a CSV-formatted file.

        Parameters
        ----------
        file_path : str, default=``"results.csv"``
            Path to the output file.
        """
        ...

    def __str__(self: Self) -> str:
        """Returns a plaintext table containing the computed metrics.

        Returns
        -------
        table : str
            Plaintext table containing the computed performance metrics.
        """

        lines = ["Metric\tValue"]
        for name, value in self.metrics.items():
            is_number = isinstance(value, numbers.Real) and not isinstance(value, bool)
            lines.append(f"{name}\t{value:.3f}" if is_number else f"{name}\t{value}")
        return "\n".join(lines)
