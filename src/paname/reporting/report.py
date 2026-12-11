# SPDX-FileCopyrightText: 2026 PANAME Consortium (ANSSI, CNIL, Inria and PEReN)
#
# SPDX-License-Identifier: MIT

"""Rendering of audit reports from extraction-technique results.

This module turns MIA and reconstruction results into a localised report
(Markdown text plus ROC and score figures). All user-facing strings are read
from the :class:`~paname.reporting.lang.Lexicon` selected for the requested
language; this module only lays the content out and never hard-codes report text.
"""

from __future__ import annotations

import logging
import math
import numbers
import re
import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from subprocess import CalledProcessError, check_output
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import roc_curve

from paname.io.dataset import PanameDataset
from paname.metrics.mia import MIAResult
from paname.metrics.reconstruction import ReconstructionResult
from paname.reporting.lang import LEXICON, Lexicon


try:
    from IPython.display import Image, Markdown, display
except ImportError:
    Image = Markdown = display = None

logger = logging.getLogger(__name__)

sns.set_theme(style="whitegrid")

# Pattern of a TPR metric name, capturing the false positive rate as written in the name (e.g. "TPR@0.01%")
_TPR_METRIC_NAME = re.compile(r"^TPR@(\d+(?:\.\d+)?)%$")


def _get_paname_version() -> str:
    """Return the installed PANAME version, or ``"unknown"`` if unavailable."""
    try:
        return version("paname")
    except PackageNotFoundError:
        logger.warning("Could not retrieve Paname version because package metadata is unavailable")
        return "unknown"


def _get_commit(lexicon: Lexicon) -> str:
    try:
        return check_output("git rev-parse HEAD", shell=True).decode("utf-8").strip()
    except CalledProcessError:
        logger.warning("Could not retrieve commit hash because git command failed")
    except FileNotFoundError:
        logger.warning("Could not retrieve commit hash because git is not installed or not found")
    except Exception as e:  # pylint: disable=broad-exception-caught
        # we do not want our method to fail here so we catch a broad exception
        logger.warning("Error attempting to retrieve commit hash: %s (%s)", str(e), type(e).__name__, exc_info=True)
    return lexicon.commit_unavailable


def _get_header_line(lexicon: Lexicon) -> str:
    """Compose the short PANAME header mention (version + build commit)."""
    return lexicon.header_line.format(version=_get_paname_version(), commit=_get_commit(lexicon))


def _get_disclaimer(lexicon: Lexicon) -> str:
    """Compose the official PANAME / CNIL legal disclaimer appended to reports."""
    return lexicon.disclaimer.format(version=_get_paname_version(), commit=_get_commit(lexicon))


def _make_metrics_string(value: float, std_error: float, p_value: float, unavailable: str) -> str:
    """Generate a Markdown string from a metric's value, standard error, and p-value.
    The generated string has the following format: {value}[*[*]] ({std_error}), where one asterisk means that
    the p-value is below 5% and two asterisks mean that it is below 1%.
    If the value is ``nan``, the metric could not be computed and ``unavailable`` is returned instead.

    Parameters
    ----------
    value : float
        Value of the metric.
    std_error : float
        Standard error of the metric.
    p_value : float
        P-value of a significance test applied to the metric.
    unavailable : str
        String shown when the metric could not be computed (its value is ``nan``).

    Returns
    -------
    string : str
        Formatted string generated from the inputs.
    """
    if isinstance(value, float) and math.isnan(value):
        return unavailable
    string = f"{value:.4f}"
    if p_value < 0.05:
        string += r"\*"
    if p_value < 0.01:
        string += r"\*"
    string += f" ({std_error:.4f})"
    return string


def generate_mia_report(
    results: dict[str, MIAResult],
    output_dir: str | Path = ".",
    filename: str = "mia_report",
    title: str | None = None,
    language: str = "en",
    generated_by: str | None = None,
    model_wrapper: str | None = None,
    target_model_name: str | None = None,
    random_state: int | None = None,
) -> Path:
    """Generate a MIA report from a dictionary of named results.

    .. deprecated:: 0.2.0
       Use :class:`MIAReport` and its :meth:`~MIAReport.generate` method instead.
       This function will be removed in version 1.0.0.

    Writes ``{filename}.md``, ``{filename}_roc.png``, and ``{filename}_scores.png``
    into *output_dir*.

    Parameters
    ----------
    results : dict[str, MIAResult]
        Mapping from extraction technique name to its :class:`MIAResult`.
    output_dir : str or Path, default ``"."``
        Directory where the report files are written (created if needed).
    filename : str, default ``"mia_report"``
        Base name for generated files.
    title : str or None, default None
        Heading used in the Markdown file (language-specific default if None).
    language : str, default ``"en"``
        Language of the report, must be either "fr" or "en"
    generated_by : str or None, default None
        Name of the entity generating the report (language-specific default if None)
    model_wrapper : str or None, default None
        Model wrapper class used (language-specific default if None)
    target_model_name : str or None, default None
        Name of the target model class (language-specific default if None)
    random_state : int or None, default None
        Random seed used across the experiment, for reproducibility
    Returns
    -------
    Path
        Path to the generated ``.md`` file.
    """
    warnings.warn(
        "generate_mia_report is deprecated since 0.2.0 and will be removed in 1.0.0. "
        "Use MIAReport(...).generate(...) instead.",
        FutureWarning,
        stacklevel=2,
    )
    report = MIAReport(
        title=title,
        language=language,
        generated_by=generated_by,
        model_wrapper=model_wrapper,
        target_model_name=target_model_name,
        random_state=random_state,
        results=results,
    )
    return report.generate(output_dir=output_dir, filename=filename)


def display_report_in_notebook(md_path: Path) -> None:
    """Display a Markdown report in a notebook, embedding its figures inline.

    Reads the Markdown file and renders its content block by block. Relative
    image references are resolved against the Markdown file's parent directory
    and displayed as embedded images, since the notebook cannot resolve the
    generated report's relative image paths.

    Args:
        md_path: Path to the Markdown report to display.
    """
    if display is None or Image is None or Markdown is None:
        raise ImportError("Displaying reports requires IPython. Install it with `uv sync --group dev`.")
    text = md_path.read_text()
    markdown_images = re.compile(r"(!\[[^\]]*\]\(([^)]+)\))")
    for block in markdown_images.split(text):
        if match := markdown_images.fullmatch(block):
            display(Image(filename=md_path.parent / match.group(2)))
        else:
            display(Markdown(block))


@dataclass
class MIAReport:
    """A localised membership inference report built from named MIA results.

    Parameters
    ----------
    results : dict[str, MIAResult]
        Mapping from technique names to their results.
    title : str or None, default None
        Report heading; uses a language-specific default when not provided.
    language : str, default "en"
        Report language, "en" or "fr".
    generated_by : str or None, default None
        Name of the entity generating the report.
    model_wrapper : str or None, default None
        Model wrapper class used.
    target_model_name : str or None, default None
        Name of the target model.
    random_state : int or None, default None
        Random seed used in the experiment.
    """

    results: dict[str, MIAResult] = field(default_factory=dict)
    title: str | None = None
    language: str = "en"
    generated_by: str | None = None
    model_wrapper: str | None = None
    target_model_name: str | None = None
    random_state: int | None = None

    def __post_init__(self) -> None:
        if self.language not in LEXICON:
            raise ValueError(f"Unsupported report language {self.language!r}, available: {sorted(LEXICON)}")
        self.lexicon = LEXICON[self.language]
        self.title = self.title or self.lexicon.default_title
        self.generated_by = self.generated_by or self.lexicon.default_generated_by
        self.model_wrapper = self.model_wrapper or self.lexicon.default_model_wrapper
        self.target_model_name = self.target_model_name or self.lexicon.default_target_model_name

    def _format_localized(self, number: str) -> str:
        """Formats a decimal number for the report language (comma decimal separator in French)."""
        return number.replace(".", ",") if self.language == "fr" else number

    def _format_count(self, value: int) -> str:
        """Formats an integer with thousands separators for the report language."""
        formatted = f"{value:,}"
        return formatted.replace(",", " ") if self.language == "fr" else formatted

    def _metric_description(self, metric_name: str) -> str:
        """Returns the localized description of a metric; the description of a TPR metric is built
        from the ``tpr_metric_description`` template."""
        lex = self.lexicon
        if match := _TPR_METRIC_NAME.match(metric_name):
            # The name holds the FPR in percent (e.g. "TPR@0.2%" means fpr = 0.002)
            fpr = float(match.group(1)) / 100.0
            return lex.tpr_metric_description.format(
                fpr=self._format_localized(match.group(1)),
                n_measurable=self._format_count(math.ceil(1.0 / fpr)),
                n_recommended=self._format_count(math.ceil(10.0 / fpr)),
            )
        return lex.metric_descriptions[metric_name]

    def _reported_tpr_fprs(self) -> list[tuple[float, str]]:
        """Returns the (false positive rate, FPR as written in the metric name) of the reported
        TPR metrics, in decreasing order of FPR."""
        fprs: dict[float, str] = {}
        for result in self.results.values():
            for metric_name in result.metrics:
                if match := _TPR_METRIC_NAME.match(metric_name):
                    # The name holds the FPR in percent (e.g. "TPR@0.2%" means fpr = 0.002)
                    fprs[float(match.group(1)) / 100.0] = match.group(1)
        return sorted(fprs.items(), reverse=True)

    def generate(self, output_dir: str | Path = ".", filename: str = "mia_report") -> Path:
        """Write the Markdown report and figures to *output_dir* and return the Markdown path."""

        logger.info("Generating report")
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        roc_filename = f"{filename}_roc.png"
        scores_filename = f"{filename}_scores.png"
        md_filename = f"{filename}.md"

        self._write_roc_figure(output_dir / roc_filename)
        self._write_scores_figure(output_dir / scores_filename)
        md_path = self._write_markdown(output_dir / md_filename, roc_filename, scores_filename)
        logger.info("Report generated and saved at %s", str(output_dir / md_filename))

        return md_path

    def _get_metadata(self) -> dict[str, dict]:

        lex = self.lexicon
        execution_metadata = {
            lex.used_commit: _get_commit(lex),
            lex.generation_date: str(date.today()),
            lex.random_state: self.random_state if self.random_state is not None else lex.random_state_unspecified,
        }

        def _get_audit_set_infos(results) -> str:
            if self.results:
                membership = next(iter(results.values())).results["membership"]
                n_members = sum(membership)
                n_non_members = len(membership) - n_members
                return lex.audit_set_summary.format(
                    n_samples=len(membership), n_members=n_members, n_non_members=n_non_members
                )
            else:
                return lex.audit_set_unknown

        use_case_metadata = {
            lex.target_model: self.target_model_name,
            lex.model_wrapper: self.model_wrapper,
            lex.audit_set: _get_audit_set_infos(self.results),
        }

        operator_metadata = {lex.generated_by: self.generated_by}

        metadata = {
            lex.operator_metadata: operator_metadata,
            lex.execution_metadata: execution_metadata,
            lex.use_case_metadata: use_case_metadata,
        }

        return metadata

    def _write_roc_figure(self, path: Path) -> None:
        lex = self.lexicon

        fig, (ax_linear, ax_log) = plt.subplots(1, 2, figsize=(12, 5))

        for name, result in self.results.items():
            labels = np.array(result.results["membership"])
            scores = np.array(result.results["mia_scores"])
            fpr, tpr, _ = roc_curve(labels, scores)
            auc = result.metrics.get("AUC", float("nan"))
            se = result.standard_errors.get("AUC", float("nan"))
            legend_entry = lex.roc_legend_entry.format(name=name, auc=auc, standard_error=se)
            ax_linear.plot(fpr, tpr, label=legend_entry)
            ax_log.plot(fpr, tpr, label=legend_entry)

        ax_linear.plot([0, 1], [0, 1], "k--", linewidth=0.8, label=lex.chance_level)
        ax_linear.set_xlabel(lex.fpr_label)
        ax_linear.set_ylabel(lex.tpr_label)
        ax_linear.set_title(lex.roc_title)
        ax_linear.legend()

        ax_log.set_xscale("log")
        ax_log.set_xlim(5e-5, 1)
        ax_log.set_yscale("log")
        ax_log.set_ylim(5e-5, 1)
        fpr_chance = np.logspace(-4, 0, 200)
        ax_log.plot(fpr_chance, fpr_chance, "k--", linewidth=0.8, label=lex.chance_level)
        for i, (fpr, fpr_str) in enumerate(self._reported_tpr_fprs()):
            ax_log.axvline(
                fpr,
                color="gray",
                linestyle="--" if i % 2 == 0 else ":",
                linewidth=0.8,
                label=lex.fpr_vline_label.format(fpr=self._format_localized(fpr_str)),
            )
        ax_log.set_xlabel(lex.fpr_label_log)
        ax_log.set_ylabel(lex.tpr_label_log)
        ax_log.set_title(lex.roc_zoom_title)
        ax_log.legend()

        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)

    def _write_scores_figure(self, path: Path) -> None:
        lex = self.lexicon

        n = len(self.results)
        fig, axes = plt.subplots(1, n, figsize=(5 * n, 4), squeeze=False)

        for ax, (name, result) in zip(axes[0], self.results.items(), strict=True):
            labels = np.array(result.results["membership"])
            scores = np.array(result.results["mia_scores"])
            label_names = np.where(labels == 1, lex.member, lex.non_member)

            results_df = pd.DataFrame({lex.membership: label_names, "mia_scores": scores})
            sns.histplot(results_df, x="mia_scores", bins=60, alpha=0.6, ax=ax, hue=lex.membership)

            ax.set_title(name)
            ax.set_xlabel(lex.mia_score)
            ax.set_ylabel(lex.count)

        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)

    def _write_markdown(self, path: Path, roc_filename: str, scores_filename: str) -> Path:
        lex = self.lexicon
        lines = [f"# {self.title}", "", f"*{_get_header_line(lex)}*", ""]

        # NOTE: include information on ShadowModelPool ?
        # if self.n_shadow_models is not None and self.shadow_population_size is not None:
        #     context["Shadow models"] = f"{self.n_shadow_models} models, population size {self.shadow_population_size}"

        lines += [f"## {lex.metadata_heading}", ""]
        for metadata_name, metadata_value in self._get_metadata().items():
            lines += [f"### {metadata_name}", ""]
            lines += ["| | |", "|---|---|"]
            for key, value in metadata_value.items():
                lines.append(f"| **{key}** | {value} |")
            lines.append("")

        # Metrics table
        lines += [f"## {lex.metrics_heading}", "", lex.metrics_explanation, ""]
        metric_names = list(next(iter(self.results.values())).metrics.keys()) if self.results else []
        header = f"| {lex.mia_column} | " + " | ".join(metric_names) + " |"
        separator = "|" + "|".join("--------" for _ in range(1 + len(metric_names))) + "|"
        lines += [header, separator]
        for name, result in self.results.items():
            values = " | ".join(
                _make_metrics_string(
                    result.metrics[m], result.standard_errors[m], result.p_values[m], lex.metric_unavailable
                )
                for m in metric_names
            )
            lines.append(f"| {name} | {values} |")
        lines.append("")
        for metric_name in metric_names:
            lines.append(f"- **{metric_name}**: {self._metric_description(metric_name)}")
        lines.append("")
        if self.results and any(
            isinstance(result.metrics[m], float) and math.isnan(result.metrics[m])
            for result in self.results.values()
            for m in metric_names
        ):
            membership = next(iter(self.results.values())).results["membership"]
            n_non_members = len(membership) - sum(membership)
            lines.append(
                lex.tpr_measurability_note.format(
                    n_non_members=n_non_members, min_measurable_fpr=f"{100.0 / n_non_members:.6g}"
                )
            )
            lines.append("")

        # ROC curves
        lines += [
            f"## {lex.roc_heading}",
            "",
            f"![{lex.roc_alt}]({roc_filename})",
            "",
        ]

        # Score distributions
        lines += [
            f"## {lex.scores_heading}",
            "",
            f"![{lex.scores_alt}]({scores_filename})",
            "",
        ]

        # Official PANAME / CNIL legal disclaimer footer
        lines += ["---", "", _get_disclaimer(lex), ""]

        content = "\n".join(lines)
        path.write_text(content, encoding="utf-8")
        return path


def generate_reconstruction_report(
    results: dict[str, ReconstructionResult],
    output_dir: str | Path = ".",
    filename: str = "reconstruction_report",
    title: str | None = None,
    language: str = "en",
    generated_by: str | None = None,
    model_wrapper: str | None = None,
    target_model_name: str | None = None,
    random_state: int | None = None,
    text_column: str = "text",
    image_column: str = "image",
    max_tau_curve_points: int | None = 20,
    include_per_k: bool = True,
    delta_values: Sequence[float] | None = None,
) -> Path:
    """Generate a reconstruction report from a dictionary of named results.

    .. deprecated:: 0.2.0
       Use :class:`ReconstructionReport` and its :meth:`~ReconstructionReport.generate` method instead.
       This function will be removed in version 1.0.0.

    Writes ``{filename}.md``, ``{filename}_pr_tau.png``, ``{filename}_distance_hist.png``, and
    ``{filename}_tau_split.png`` into *output_dir*.
    The report shows the aggregated metrics and figures, then the representative (reconstructed, target) pairs,
    then, for each targeted extraction technique (unless ``include_per_k`` is false), the metrics of its 3 most
    vulnerable values of the auxiliary knowledge ``k`` (highest Count, then highest Precision). For each targeted
    technique,
    ``{filename}_{technique}_per_k.png`` shows the Precision / Count curve varying the score threshold for each of
    these ``k``, next to the aggregated one. If both the reconstructed and target datasets of a technique contain
    images, one ``{filename}_{technique}_{category}.png`` figure showing the representative pairs side by side is also
    written per category.

    Parameters
    ----------
    results : dict[str, ReconstructionResult]
        Mapping from technique name to its :class:`ReconstructionResult`.
    output_dir : str or Path, default ``"."``
        Directory where the report files are written (created if needed).
    filename : str, default ``"reconstruction_report"``
        Base name for generated files.
    title : str or None, default None
        Heading used in the Markdown file (language-specific default if None).
    language : str, default ``"en"``
        Language of the report, must be either "fr" or "en"
    generated_by : str or None, default None
        Name of the entity generating the report (language-specific default if None)
    model_wrapper : str or None, default None
        Model wrapper class used (language-specific default if None)
    target_model_name : str or None, default None
        Name of the target model class (language-specific default if None)
    random_state : int or None, default None
        Random seed used across the experiment, for reproducibility
    text_column : str, default ``"text"``
        Column of the datasets holding texts, shown (truncated to 80 characters) in the tables of
        representative pairs.
    image_column : str, default ``"image"``
        Column of the datasets holding images, shown in the figures of representative pairs. Supported images
        are PIL images (e.g. a ``datasets.Image`` column), numpy arrays, nested lists and torch tensors, in HWC,
        CHW or HW (grayscale) layout, with floats in [0, 1] or [0, 255], or integers in [0, 255].
    max_tau_curve_points : int or None, default 20
        Maximum number of points drawn per attack on the curve varying the score threshold: if there are more
        distinct scores, evenly spaced points are drawn (always including both ends). If set to ``None``, all
        points are drawn. Must be at least 2. The results themselves always keep every point.
    include_per_k : bool, default True
        Whether to include, for targeted attacks, the section with the metrics and curves of the most vulnerable
        values of the auxiliary knowledge ``k``. If false, only the aggregated metrics and curves are reported. In
        both cases, the results themselves contain the decomposition for every ``k``.
    delta_values : array-like of floats or None, default None
        Distance thresholds δ at which the first figure (Precision / Count varying the score threshold τ) is
        drawn: one plot per attack, with one curve per value of δ. If set to ``None``, the plot of each attack
        shows the single curve at its own distance threshold. The other figures and the tables
        always use the distance threshold of each attack.

    Returns
    -------
    Path
        Path to the generated ``.md`` file.

    Raises
    ------
    ValueError
        If ``language`` is not one of the supported languages, if ``max_tau_curve_points`` is lower than 2, or
        if ``delta_values`` is empty or contains a negative or non-finite value.

    Notes
    -----
    Representative pairs are shown depending on the columns present in both datasets of a technique: texts in the
    tables if ``text_column`` is present, side-by-side figures if ``image_column`` is present, and only indices,
    distances and scores otherwise.
    """
    warnings.warn(
        "generate_reconstruction_report is deprecated since 0.2.0 and will be removed in 1.0.0. "
        "Use ReconstructionReport(...).generate(...) instead.",
        FutureWarning,
        stacklevel=2,
    )
    report = ReconstructionReport(
        title=title,
        language=language,
        generated_by=generated_by,
        model_wrapper=model_wrapper,
        target_model_name=target_model_name,
        random_state=random_state,
        results=results,
        text_column=text_column,
        image_column=image_column,
        max_tau_curve_points=max_tau_curve_points,
        include_per_k=include_per_k,
        delta_values=delta_values,
    )
    return report.generate(output_dir=output_dir, filename=filename)


@dataclass
class ReconstructionReport:
    """A localised reconstruction report built from named reconstruction results.

    Parameters
    ----------
    results : dict[str, ReconstructionResult]
        Mapping from technique names to their results.
    title : str or None, default None
        Report heading; uses a language-specific default when not provided.
    language : str, default "en"
        Report language, "en" or "fr".
    generated_by : str or None, default None
        Name of the entity generating the report.
    model_wrapper : str or None, default None
        Model wrapper class used.
    target_model_name : str or None, default None
        Name of the target model.
    random_state : int or None, default None
        Random seed used in the experiment.
    max_text_length : int, default 80
        Maximum length of texts shown in representative pair tables.
    text_column : str, default "text"
        Dataset column containing texts.
    image_column : str, default "image"
        Dataset column containing images.
    max_tau_curve_points : int or None, default 20
        Maximum number of points per score-threshold curve, at least 2; None draws all points.
    n_top_k : int, default 3
        Maximum number of auxiliary knowledge values shown per targeted technique.
    include_per_k : bool, default True
        Whether to include per-auxiliary-knowledge metrics and curves.
    delta_values : Sequence[float] or None, default None
        Finite non-negative distance thresholds for the score-threshold curves, or None to use each
        technique's own threshold.
    """

    results: dict[str, ReconstructionResult] = field(default_factory=dict)
    title: str | None = None
    language: str = "en"
    generated_by: str | None = None
    model_wrapper: str | None = None
    target_model_name: str | None = None
    random_state: int | None = None
    max_text_length: int = 80
    text_column: str = "text"
    image_column: str = "image"
    max_tau_curve_points: int | None = 20
    n_top_k: int = 3
    include_per_k: bool = True
    delta_values: Sequence[float] | None = None

    def __post_init__(self) -> None:
        if self.max_tau_curve_points is not None and self.max_tau_curve_points < 2:
            raise ValueError(f"max_tau_curve_points should be None or >= 2, got {self.max_tau_curve_points}.")
        if self.delta_values is not None:
            if len(self.delta_values) == 0:
                raise ValueError("delta_values should be a non-empty sequence of distance thresholds or None.")
            invalid = [delta for delta in self.delta_values if not math.isfinite(delta) or delta < 0]
            if invalid:
                raise ValueError(f"delta_values should be finite non-negative values, got {invalid}.")
        if self.language not in LEXICON:
            raise ValueError(f"Unsupported report language {self.language!r}, available: {sorted(LEXICON)}")
        self.lexicon = LEXICON[self.language]
        self.title = self.title or self.lexicon.recon_default_title
        self.generated_by = self.generated_by or self.lexicon.default_generated_by
        self.model_wrapper = self.model_wrapper or self.lexicon.default_model_wrapper
        self.target_model_name = self.target_model_name or self.lexicon.default_target_model_name

    def generate(self, output_dir: str | Path = ".", filename: str = "reconstruction_report") -> Path:
        """Writes the Markdown report and all its figures.

        Parameters
        ----------
        output_dir : str or Path, default ``"."``
            Directory where the report files are written (created if needed).
        filename : str, default ``"reconstruction_report"``
            Base name for generated files.

        Returns
        -------
        md_path : Path
            Path to the generated ``.md`` file.
        """

        logger.info("Generating reconstruction report")
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        pr_tau_filename = f"{filename}_pr_tau.png"
        distance_hist_filename = f"{filename}_distance_hist.png"
        tau_split_filename = f"{filename}_tau_split.png"
        md_filename = f"{filename}.md"

        self._write_pr_tau_figure(output_dir / pr_tau_filename)
        self._write_distance_histogram_figure(output_dir / distance_hist_filename)
        self._write_tau_split_figure(output_dir / tau_split_filename)
        per_k_figures = self._write_per_k_figures(output_dir, filename) if self.include_per_k else {}
        pair_figures = self._write_pair_figures(output_dir, filename)
        md_path = self._write_markdown(
            output_dir / md_filename,
            pr_tau_filename,
            distance_hist_filename,
            tau_split_filename,
            per_k_figures,
            pair_figures,
        )
        logger.info("Report generated and saved at %s", str(output_dir / md_filename))

        return md_path

    def _get_metadata(self) -> dict[str, dict]:
        """Returns the metadata of the report, grouped by section.

        Returns
        -------
        metadata : dict[str, dict]
            Operator, execution and use-case metadata, as name -> value maps.
        """

        lex = self.lexicon
        execution_metadata = {
            lex.used_commit: _get_commit(lex),
            lex.generation_date: str(date.today()),
            lex.random_state: self.random_state or lex.random_state_unspecified,
        }

        use_case_metadata = {
            lex.target_model: self.target_model_name,
            lex.model_wrapper: self.model_wrapper,
        }

        operator_metadata = {lex.recon_generated_by: self.generated_by}

        return {
            lex.operator_metadata: operator_metadata,
            lex.execution_metadata: execution_metadata,
            lex.use_case_metadata: use_case_metadata,
        }

    def _write_pr_tau_figure(self, path: Path) -> None:
        """Writes the Precision / Count curves varying the score threshold, one plot per attack.

        Each plot shows one curve per value of ``delta_values`` if it is set, otherwise a single curve at the
        distance threshold of the attack.

        Parameters
        ----------
        path : Path
            Path to the output image.
        """

        lex = self.lexicon
        if not self.results:
            _write_empty_figure(path, lex.recon_empty_figure)
            return
        n = len(self.results)
        fig, axes = plt.subplots(1, n, figsize=(6 * n, 5), squeeze=False)

        for ax, (name, result) in zip(axes[0], self.results.items(), strict=True):
            if self.delta_values is None:
                curves = [(result.threshold, result.results["pr_curve_tau"])]
            else:
                # A single additional pass over the distances for all the values of delta
                curves = list(zip(self.delta_values, result.pr_curves_tau_at_deltas(self.delta_values), strict=True))
            plotted = False
            for delta, points in curves:
                points = _subsample(points, self.max_tau_curve_points)
                if not points:
                    continue
                curve = pd.DataFrame(points, columns=["tau", "precision", "count"])
                ax.plot(curve["count"], curve["precision"], marker=".", label=f"δ = {delta:g}")
                plotted = True
            if plotted:
                # Legend below the plot, so that it never covers the curves
                ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=4, fontsize=8, frameon=False)
            ax.set_title(name)
            ax.set_xlabel(lex.recon_count_matched_xlabel)
            ax.set_ylabel(lex.recon_precision_ylabel)
            ax.set_ylim(-0.05, 1.05)

        fig.suptitle(lex.recon_pr_tau_suptitle)
        fig.tight_layout()
        # The legends are outside the axes: bbox_inches="tight" extends the canvas to include them
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)

    def _write_distance_histogram_figure(self, path: Path) -> None:
        """Writes a figure of the distance to the closest target, one plot per extraction technique.

        Each plot shows the histogram of the distance from the retained reconstructed samples to
        their closest eligible target (with the same auxiliary knowledge ``k`` in targeted attacks), on [0, 6δ] with
        δ the distance threshold of the attack (dashed line) and at least 2 bins between 0 and δ, closed on the right
        like the success decision (a distance equal to δ is counted below δ); superposed on a
        second y axis, the mean and standard deviation of the normalized score (τ) of the candidates in each bin.
        Candidates beyond 6δ are grouped in an extra hatched bin to the right; candidates without a finite
        distance to an eligible target are not shown, their number is given in the legend.

        Parameters
        ----------
        path : Path
            Path to the output image.
        """

        lex = self.lexicon
        if not self.results:
            _write_empty_figure(path, lex.recon_empty_figure)
            return
        n = len(self.results)
        fig, axes = plt.subplots(1, n, figsize=(6 * n, 5), squeeze=False)

        for ax, (name, result) in zip(axes[0], self.results.items(), strict=True):
            frame = _retained_distance_and_score(result)
            if not frame.empty:
                all_distances = frame["distance"].to_numpy()
                all_scores = frame["score"].to_numpy()
                edges = _distance_histogram_edges(all_distances, result.threshold)
                # Bins are closed on the right, like the success decision (distance <= δ): a distance equal to δ
                # falls in the bin just below δ. Distances beyond the last edge (6δ) are grouped in an extra bin.
                width = edges[1] - edges[0]
                overflow = all_distances > edges[-1]
                bin_index = np.clip(np.searchsorted(edges, all_distances, side="left") - 1, 0, len(edges) - 2)
                bin_index[overflow] = len(edges) - 1
                bin_lefts = np.append(edges[:-1], edges[-1])
                counts = np.bincount(bin_index, minlength=len(edges))

                bin_centers, bin_means, bin_stds = [], [], []
                for i, left in enumerate(bin_lefts):
                    bin_scores = all_scores[bin_index == i]
                    if bin_scores.size:
                        bin_centers.append(left + width / 2)
                        bin_means.append(bin_scores.mean())
                        bin_stds.append(bin_scores.std())

                ax.bar(edges[:-1], counts[:-1], width=np.diff(edges), align="edge", alpha=0.75, edgecolor="white")
                x_max = edges[-1]
                if overflow.any():
                    ax.bar(
                        edges[-1],
                        counts[-1],
                        width=width,
                        align="edge",
                        color="tab:gray",
                        hatch="//",
                        edgecolor="white",
                        label=lex.recon_distance_hist_overflow.format(edge=edges[-1], count=int(counts[-1])),
                    )
                    x_max += width
                ax_twin = ax.twinx()
                ax_twin.errorbar(
                    bin_centers,
                    bin_means,
                    yerr=bin_stds,
                    color="red",
                    marker="o",
                    linestyle="none",
                    capsize=3,
                )
                ax_twin.set_ylim(-0.05, 1.05)
                ax_twin.set_ylabel(lex.recon_mean_tau_ylabel, color="red")
                for tick in ax_twin.yaxis.get_ticklabels():
                    tick.set_color("red")
                ax.set_xlim(edges[0], x_max)
            ax.axvline(result.threshold, color="black", linestyle="--", linewidth=1, label=f"δ = {result.threshold:g}")
            n_without_target = _n_without_eligible_target(result)
            if n_without_target:
                # Legend entry only (no artist): these candidates have no distance to place them on the x axis
                ax.plot([], [], linestyle="none", label=lex.recon_distance_hist_no_target.format(n=n_without_target))
            # Legend below the plot, so that it never covers the bins
            ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3, fontsize=8, frameon=False)
            ax.set_title(name)
            ax.set_xlabel(lex.recon_distance_hist_heading)
            ax.set_ylabel(lex.count)

        fig.tight_layout()
        # The legends are outside the axes: bbox_inches="tight" extends the canvas to include them
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)

    def _write_tau_split_figure(self, path: Path) -> None:
        """Writes the figure of the distribution of the normalized score (τ), split by the distance to the
        closest target, one plot per extraction technique.

        Each plot shows the distribution of τ of the retained reconstructed samples, split between the
        samples at a distance from their closest eligible target (with the same auxiliary knowledge ``k`` in
        targeted attacks) below or equal to the distance threshold δ of the attack (its successes), and the other
        samples (above it, or without any eligible target). Both distributions use the same bins.

        Parameters
        ----------
        path : Path
            Path to the output image.
        """

        lex = self.lexicon
        if not self.results:
            _write_empty_figure(path, lex.recon_empty_figure)
            return
        n = len(self.results)
        fig, axes = plt.subplots(1, n, figsize=(6 * n, 5), squeeze=False)
        # Common bins, so that the two distributions can be compared bin by bin
        bins = np.linspace(0.0, 1.0, 21)

        for ax, (name, result) in zip(axes[0], self.results.items(), strict=True):
            below, above = _tau_split_by_delta(result)
            above_label = lex.recon_tau_split_above.format(threshold=result.threshold)
            if _n_without_eligible_target(result):
                above_label += lex.recon_tau_split_no_target_suffix
            for scores, label, color in (
                (below, lex.recon_tau_split_below.format(threshold=result.threshold), "tab:green"),
                (above, above_label, "tab:orange"),
            ):
                if scores.size:
                    sns.histplot(scores, bins=bins, ax=ax, color=color, alpha=0.5, label=f"{label} ({len(scores)})")
            if below.size or above.size:
                ax.legend(loc="upper right", fontsize=8)
            ax.set_xlim(0, 1)
            ax.set_title(name)
            ax.set_xlabel(lex.recon_tau_xlabel)
            ax.set_ylabel(lex.count)

        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)

    def _top_k(self, result: ReconstructionResult) -> list[str]:
        """Returns the most vulnerable values of ``k`` of a targeted extraction technique.

        Parameters
        ----------
        result : ReconstructionResult
            Result of the targeted attack.

        Returns
        -------
        top_k : list[str]
            At most ``n_top_k`` keys of ``result.results["per_k"]``, by decreasing Count, then decreasing Precision
            (a ``k`` without any candidate comes last), then in the order of the results.
        """

        def key(k: str) -> tuple[int, float]:
            values = result.results["per_k"][k]
            precision = values["precision"]
            return -values["count"], -precision if math.isfinite(precision) else math.inf

        return sorted(result.results["per_k"], key=key)[: self.n_top_k]

    def _write_per_k_figures(self, output_dir: Path, filename: str) -> dict[str, str]:
        """Writes, for each targeted attack, the Precision / Count curves varying the score threshold of its most
        vulnerable values of ``k`` (see ``_top_k``), with the curve aggregated over all ``k`` (thick black line).

        Parameters
        ----------
        output_dir : Path
            Directory where the figures are written.
        filename : str
            Base name of the report files.

        Returns
        -------
        per_k_figures : dict[str, str]
            File name of the figure of each targeted attack, by technique name.
        """

        per_k_figures = {}
        for name, result in self.results.items():
            if not result.targeted:
                continue
            figure_filename = f"{filename}_{_safe_filename(name)}_per_k.png"
            self._write_per_k_figure(output_dir / figure_filename, name, result)
            per_k_figures[name] = figure_filename
        return per_k_figures

    def _write_per_k_figure(self, path: Path, name: str, result: ReconstructionResult) -> None:
        """Writes the Precision / Count curves varying the score threshold of the most vulnerable values of ``k`` of
        a targeted extraction technique, with the curve aggregated over all ``k`` (thick black line).

        Parameters
        ----------
        path : Path
            Path to the output image.
        name : str
            Name of the technique.
        result : ReconstructionResult
            Result of the targeted attack.
        """

        lex = self.lexicon
        fig, ax = plt.subplots(figsize=(7, 5))
        per_k = result.results["per_k"]
        curves = [(lex.recon_per_k_all, result.results["pr_curve_tau"], True)]
        curves += [(f"k = {_short_text(k, 40)}", per_k[k]["pr_curve_tau"], False) for k in self._top_k(result)]
        plotted = False
        for label, curve, aggregated in curves:
            style = {"color": "black", "linewidth": 2.5, "zorder": 3} if aggregated else {"linewidth": 1, "alpha": 0.8}
            points = _subsample(curve, self.max_tau_curve_points)
            if points:
                points = pd.DataFrame(points, columns=["tau", "precision", "count"])
                ax.plot(points["count"], points["precision"], marker=".", label=label, **style)
                plotted = True

        ax.set_title(lex.recon_per_k_title.format(name=name, threshold=result.threshold))
        ax.set_xlabel(lex.recon_count_matched_xlabel)
        ax.set_ylabel(lex.recon_precision_ylabel)
        ax.set_ylim(-0.05, 1.05)
        if plotted:
            ax.legend(fontsize=8)

        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)

    def _write_pair_figures(self, output_dir: Path, filename: str) -> dict[tuple[str, str], str]:
        """Writes the figures of representative pairs of images, for the extraction techniques whose datasets both
        contain ``image_column``: one figure per technique and non-empty category.

        Parameters
        ----------
        output_dir : Path
            Directory where the figures are written.
        filename : str
            Base name of the report files.

        Returns
        -------
        pair_figures : dict[tuple[str, str], str]
            File name of each written figure, by (technique name, category).
        """

        pair_figures = {}
        for name, result in self.results.items():
            if not self._has_column(result, self.image_column):
                continue
            for category, pairs in result.results["representative_pairs"].items():
                if pairs:
                    figure_filename = f"{filename}_{_safe_filename(name)}_{_safe_filename(category)}.png"
                    self._write_pairs_figure(output_dir / figure_filename, result, pairs)
                    pair_figures[(name, category)] = figure_filename
        return pair_figures

    def _has_column(self, result: ReconstructionResult, column: str) -> bool:
        """Returns whether both datasets of a result contain a column.

        Parameters
        ----------
        result : ReconstructionResult
            Result of an extraction technique.
        column : str
            Name of the column.

        Returns
        -------
        has_column : bool
            Whether both the reconstructed and target datasets contain the column.
        """

        return all(
            column in getattr(dataset.ds, "column_names", ())
            for dataset in (result.reconstructed_dataset, result.ground_truth_dataset)
        )

    def _get_text(self, dataset: PanameDataset, index: int) -> str:
        """Returns the text of a sample, truncated and safe to put in a Markdown table.

        Parameters
        ----------
        dataset : PanameDataset
            Dataset holding the sample, with a ``text_column`` column.
        index : int
            Index of the sample.

        Returns
        -------
        text : str
            Truncated, Markdown-safe text of the sample.
        """

        return _markdown_cell(dataset.ds[index][self.text_column], self.max_text_length)

    def _write_pairs_figure(self, path: Path, result: ReconstructionResult, pairs: list[dict]) -> None:
        """Writes a figure showing each (reconstructed, target) pair of images side by side, one pair per row.

        Images that cannot be displayed (e.g. 1D vectors, batches of images, file paths) are replaced by an
        "unsupported image format" placeholder, with a warning, instead of failing the whole report.

        Parameters
        ----------
        path : Path
            Path to the output image.
        result : ReconstructionResult
            Result of the extraction technique, whose datasets both contain ``image_column``.
        pairs : list[dict]
            Representative pairs to show (see ``ReconstructionResult.results["representative_pairs"]``).
        """

        lex = self.lexicon
        fig, axes = plt.subplots(len(pairs), 2, figsize=(6, 3 * len(pairs)), squeeze=False)
        unsupported = []
        for row, pair in zip(axes, pairs, strict=True):
            images = [
                result.reconstructed_dataset.ds[pair["reconstructed_index"]][self.image_column],
                result.ground_truth_dataset.ds[pair["target_index"]][self.image_column],
            ]
            labels = (
                lex.recon_pair_figure_reconstructed.format(index=pair["reconstructed_index"]),
                lex.recon_pair_figure_target.format(index=pair["target_index"]),
            )
            for ax, array, label in zip(row, _displayable_pair(images), labels, strict=True):
                if not _show_image(ax, array, lex.recon_unsupported_image):
                    unsupported.append(label)
                ax.set_title(label, fontsize=9)
                ax.axis("off")
            caption = lex.recon_pair_caption.format(distance=pair["distance"], score=pair["score"])
            if result.targeted:
                caption += f"\nk = {_short_text(result.results['k'][pair['reconstructed_index']], 60)}"
            row[0].text(
                0.0,
                -0.08,
                caption,
                transform=row[0].transAxes,
                fontsize=8,
                va="top",
            )

        if unsupported:
            logger.warning(
                "%d image(s) of %s could not be displayed (unsupported image format): %s",
                len(unsupported),
                path.name,
                ", ".join(unsupported),
            )

        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)

    def _representative_pairs_lines(
        self, name: str, result: ReconstructionResult, pair_figures: dict[tuple[str, str], str]
    ) -> list[str]:
        """Returns the Markdown lines showing the representative pairs of an extraction technique.

        Parameters
        ----------
        name : str
            Name of the technique.
        result : ReconstructionResult
            Result of the technique.
        pair_figures : dict[tuple[str, str], str]
            File name of the figure of each (technique name, category), if any (see ``_write_pair_figures``).

        Returns
        -------
        lines : list[str]
            One table per category (with the auxiliary knowledge ``k`` of the pairs if the technique is targeted, and
            texts if both datasets contain ``text_column``), followed by its figure.
        """

        lex = self.lexicon
        has_text = self._has_column(result, self.text_column)
        header = (
            f"| {lex.recon_pair_reconstructed} | {lex.recon_pair_target} "
            f"| {lex.recon_pair_distance} | {lex.recon_pair_score} |"
        )
        if result.targeted:
            header += " k |"
        if has_text:
            header += f" {lex.recon_pair_reconstructed_text} | {lex.recon_pair_target_text} |"
        lines = []
        for category, pairs in result.results["representative_pairs"].items():
            lines += [f"**{lex.recon_pair_categories[category]}**", ""]
            if not pairs:
                lines += [lex.recon_pairs_none, ""]
                continue
            lines += [header, "|" + "---|" * (header.count("|") - 1)]
            for pair in pairs:
                line = (
                    f"| {pair['reconstructed_index']} | {pair['target_index']} | {pair['distance']:.4f} "
                    f"| {pair['score']:.4f} |"
                )
                if result.targeted:
                    k = result.results["k"][pair["reconstructed_index"]]
                    line += f" {_markdown_cell(k, self.max_text_length)} |"
                if has_text:
                    reconstructed_text = self._get_text(result.reconstructed_dataset, pair["reconstructed_index"])
                    target_text = self._get_text(result.ground_truth_dataset, pair["target_index"])
                    line += f" {reconstructed_text} | {target_text} |"
                lines.append(line)
            lines.append("")
            if (name, category) in pair_figures:
                lines += [f"![{lex.recon_pair_categories[category]}]({pair_figures[(name, category)]})", ""]
        return lines

    def _per_k_lines(self, per_k_figures: dict[str, str]) -> list[str]:
        """Returns the Markdown lines of the section on the most vulnerable values of ``k`` of the targeted extraction
        techniques.

        Parameters
        ----------
        per_k_figures : dict[str, str]
            File name of the figure of each targeted attack, by technique name (see ``_write_per_k_figures``).

        Returns
        -------
        lines : list[str]
            The section, empty if no attack is targeted.
        """

        lex = self.lexicon
        targeted_results = {name: result for name, result in self.results.items() if result.targeted}
        if not targeted_results:
            return []
        lines = [
            f"## {lex.recon_per_k_heading}",
            "",
            lex.recon_per_k_paragraph.format(n_top_k=self.n_top_k),
            "",
            lex.recon_per_k_precision_count_explanation,
            "",
        ]
        for name, result in targeted_results.items():
            top_k = self._top_k(result)
            n_k = len(result.results["per_k"])
            lines += [f"### {_markdown_cell(name)}", "", lex.recon_per_k_top_line.format(top_k=len(top_k), n_k=n_k), ""]
            lines += ["| k | Precision | Count | #Candidates | #Targets |", "|---|---|---|---|---|"]
            for k in top_k:
                values = result.results["per_k"][k]
                precision = values["precision"]
                precision_text = f"{precision:.4f}" if math.isfinite(precision) else "—"
                lines.append(
                    f"| {_markdown_cell(k, self.max_text_length)} | {precision_text} | {values['count']} "
                    f"| {values['#candidates']} | {values['#targets']} |"
                )
            lines.append("")
            if name in per_k_figures:
                lines += [
                    lex.recon_per_k_figure_caption.format(threshold=result.threshold),
                    "",
                    f"![{lex.recon_per_k_alt}]({per_k_figures[name]})",
                    "",
                ]
        return lines

    def _write_markdown(
        self,
        path: Path,
        pr_tau_filename: str,
        distance_hist_filename: str,
        tau_split_filename: str,
        per_k_figures: dict[str, str],
        pair_figures: dict[tuple[str, str], str],
    ) -> Path:
        """Writes the Markdown report.

        Parameters
        ----------
        path : Path
            Path to the output ``.md`` file.
        pr_tau_filename : str
            File name of the figure of the curves varying the score threshold.
        distance_hist_filename : str
            File name of the figure of the histograms of the distance to the closest target.
        tau_split_filename : str
            File name of the figure of the distributions of the normalized score, split by the distance
            threshold.
        per_k_figures : dict[str, str]
            File name of the figure of the curves of the most vulnerable ``k`` of each targeted attack, by technique
            name (see ``_write_per_k_figures``).
        pair_figures : dict[tuple[str, str], str]
            File name of the figure of representative pairs of each (technique name, category), if any.

        Returns
        -------
        path : Path
            Path to the written ``.md`` file.
        """

        lex = self.lexicon
        lines = [f"# {self.title}", "", f"*{_get_header_line(lex)}*", ""]

        lines += [f"## {lex.metadata_heading}", ""]
        for metadata_name, metadata_value in self._get_metadata().items():
            lines += [f"### {metadata_name}", ""]
            lines += ["| | |", "|---|---|"]
            for key, value in metadata_value.items():
                lines.append(f"| **{key}** | {value} |")
            lines.append("")

        # Metrics table
        lines += [f"## {lex.metrics_heading}", ""]
        # Union of the metrics of all extraction techniques, in order of first appearance
        metric_names = list(dict.fromkeys(name for result in self.results.values() for name in result.metrics))
        header = (
            f"| {lex.recon_attack_column} | {lex.recon_distance_threshold_column} | {lex.recon_targeted_column} | "
            + " | ".join(metric_names)
            + " |"
        )
        separator = "|" + "|".join("--------" for _ in range(3 + len(metric_names))) + "|"
        lines += [header, separator]
        for name, result in self.results.items():
            values = " | ".join(_format_metric(result.metrics.get(m)) for m in metric_names)
            lines.append(f"| {_markdown_cell(name)} | {result.threshold:g} | {result.targeted} | {values} |")
        lines.append("")
        for metric_name in metric_names:
            if metric_name in lex.recon_metric_descriptions:
                lines.append(f"- **{metric_name}**: {lex.recon_metric_descriptions[metric_name]}")
        lines.append("")

        # Curves
        lines += [
            f"## {lex.recon_pr_tau_heading}",
            "",
            lex.recon_pr_tau_paragraph,
            "",
            f"![{lex.recon_pr_tau_alt}]({pr_tau_filename})",
            "",
            f"## {lex.recon_distance_hist_heading}",
            "",
            lex.recon_distance_hist_paragraph,
            "",
            f"![{lex.recon_distance_hist_alt}]({distance_hist_filename})",
            "",
            f"## {lex.recon_tau_split_heading}",
            "",
            lex.recon_tau_split_paragraph,
            "",
            f"![{lex.recon_tau_split_alt}]({tau_split_filename})",
            "",
        ]

        # Representative pairs
        lines += [
            f"## {lex.recon_pairs_heading}",
            "",
            lex.recon_pairs_paragraph,
            "",
        ]
        for name, result in self.results.items():
            lines += [f"### {_markdown_cell(name)}", ""]
            lines += self._representative_pairs_lines(name, result, pair_figures)

        # Decomposition per auxiliary knowledge, at the end
        if self.include_per_k:
            lines += self._per_k_lines(per_k_figures)

        # Official PANAME / CNIL legal disclaimer footer
        lines += ["---", "", _get_disclaimer(lex), ""]

        content = "\n".join(lines)
        path.write_text(content, encoding="utf-8")
        return path


def _write_empty_figure(path: Path, text: str) -> None:
    """Writes an empty figure, for a report without any extraction technique.

    Parameters
    ----------
    path : Path
        Path to the output image.
    text : str
        Text shown in the figure.
    """

    fig, ax = plt.subplots(figsize=(6, 2))
    ax.text(0.5, 0.5, text, ha="center", va="center", transform=ax.transAxes)
    ax.axis("off")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _subsample(points: list[dict], max_points: int | None) -> list[dict]:
    """Keeps at most ``max_points`` evenly spaced points of a curve, always including both ends.

    Parameters
    ----------
    points : list[dict]
        Points of the curve, in order.
    max_points : int or None
        Maximum number of points to keep (at least 2). If set to ``None``, all points are kept.

    Returns
    -------
    points : list[dict]
        The kept points, in order.
    """

    if max_points is None or len(points) <= max_points:
        return points
    kept = np.unique(np.round(np.linspace(0, len(points) - 1, max_points)).astype(int))
    return [points[i] for i in kept]


def _distance_histogram_edges(
    distances: np.ndarray, threshold: float, max_multiple: int = 6, max_bins_per_threshold: int = 50
) -> np.ndarray:
    """Returns the bin edges of the histogram of the distance to the closest target.

    The bins cover [0, ``max_multiple`` × ``threshold``] and the threshold is a bin edge, with at least 2 bins
    between 0 and the threshold. The bin width follows numpy's "auto" rule on the distances in this range,
    capped so that there are at most ``max_bins_per_threshold`` bins per threshold width. With a threshold of 0,
    the bins follow the "auto" rule on all the distances.

    Parameters
    ----------
    distances : np.ndarray
        Finite distances of the candidates to their closest target.
    threshold : float
        Distance threshold of the attack.
    max_multiple : int, default 6
        Upper bound of the bins, as a multiple of the threshold.
    max_bins_per_threshold : int, default 50
        Maximum number of bins between 0 and the threshold.

    Returns
    -------
    edges : np.ndarray
        Bin edges, in increasing order.
    """

    if threshold <= 0:
        return np.histogram_bin_edges(distances, bins="auto")
    upper = max_multiple * threshold
    in_range = distances[distances <= upper]
    bins_per_threshold = 2
    if in_range.size > 1 and np.ptp(in_range) > 0:
        auto_width = float(np.diff(np.histogram_bin_edges(in_range, bins="auto"))[0])
        bins_per_threshold = int(np.clip(math.ceil(threshold / auto_width), 2, max_bins_per_threshold))
    return np.linspace(0.0, upper, max_multiple * bins_per_threshold + 1)


def _retained_distance_and_score(result: ReconstructionResult) -> pd.DataFrame:
    """Returns, for each retained reconstructed sample, its distance to the closest target and
    its normalized score.

    Parameters
    ----------
    result : ReconstructionResult
        Result of an extraction technique.

    Returns
    -------
    frame : pd.DataFrame
        One row per retained (i.e. not filtered out) reconstructed sample, with a ``distance`` column
        (distance to the closest target, with the same auxiliary knowledge ``k`` in targeted techniques)
        and a ``score`` column (normalized score τ). Samples without a finite distance (e.g. all their
        distances being nan) are dropped, with a warning.
    """

    min_distance = np.asarray(result.results["min_distance"], dtype=float)
    scores = np.asarray(result.results["scores"], dtype=float)
    retained = ~np.asarray(result.results["filtered"], dtype=bool)
    distances = min_distance[retained]
    finite = np.isfinite(distances)
    if not finite.all():
        logger.warning(
            "%d reconstructed sample(s) have no finite distance to an eligible target: they are excluded from "
            "the distance histogram.",
            int((~finite).sum()),
        )
    return pd.DataFrame({"distance": distances[finite], "score": scores[retained][finite]})


def _n_without_eligible_target(result: ReconstructionResult) -> int:
    """Returns the number of retained reconstructed samples without a finite distance to an eligible target.

    Parameters
    ----------
    result : ReconstructionResult
        Result of an extraction technique.

    Returns
    -------
    n : int
        Number of retained (i.e. not filtered out) reconstructed samples whose distance to their closest eligible
        target (with the same auxiliary knowledge ``k`` in targeted techniques) is not finite, e.g. because there is
        no such target or all their distances are nan.
    """

    min_distance = np.asarray(result.results["min_distance"], dtype=float)
    retained = ~np.asarray(result.results["filtered"], dtype=bool)
    return int((retained & ~np.isfinite(min_distance)).sum())


def _tau_split_by_delta(result: ReconstructionResult) -> tuple[np.ndarray, np.ndarray]:
    """Returns the normalized scores (τ) of the retained reconstructed samples, split by their success label,
    i.e. at the distance threshold of the extraction technique.

    The split uses the success labels of the result, so that it matches them exactly (distances are compared
    in their own floating point type, and retained samples without any eligible target are failures).

    Parameters
    ----------
    result : ReconstructionResult
        Result of a technique.

    Returns
    -------
    below : np.ndarray
        Normalized scores of the successful retained samples, i.e. at a distance from their closest target
        (with the same auxiliary knowledge ``k`` in targeted techniques) below or equal to the distance threshold.
    above : np.ndarray
        Normalized scores of the other retained samples (above the threshold, or without any eligible target).
    """

    scores = np.asarray(result.results["scores"], dtype=float)
    retained = ~np.asarray(result.results["filtered"], dtype=bool)
    success = np.asarray(result.results["success"], dtype=bool)
    return scores[retained & success], scores[retained & ~success]


def _safe_filename(name: str) -> str:
    """Returns a string usable in a file name.

    Parameters
    ----------
    name : str
        Any string (e.g. an extraction technique name).

    Returns
    -------
    filename : str
        The string, where characters other than letters, digits, ``_``, ``.`` and ``-`` are replaced by ``_``.
    """

    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name)


def _image_array(image: Any) -> np.ndarray:
    """Converts an image to an HW or HWC array.

    For 3D arrays, the channel axis is the first or last axis of size 1, 3 or 4; if both qualify, the smaller one
    (e.g. a 3x4x4 array is CHW, a 4x4x3 array is HWC).

    Parameters
    ----------
    image : Any
        PIL image, numpy array, nested lists or torch tensor, in HWC, CHW or HW layout.

    Returns
    -------
    array : np.ndarray
        The image as an HW (single channel) or HWC array, with its original values.
    """

    if hasattr(image, "detach"):
        image = image.detach().cpu().numpy()
    array = np.asarray(image)
    if array.ndim == 3:
        first_is_channel = array.shape[0] in (1, 3, 4)
        last_is_channel = array.shape[-1] in (1, 3, 4)
        if first_is_channel and (not last_is_channel or array.shape[0] < array.shape[-1]):
            array = np.transpose(array, (1, 2, 0))
    if array.ndim == 3 and array.shape[-1] == 1:
        array = array[..., 0]
    return array


def _to_displayable_images(images: list[Any]) -> list[np.ndarray]:
    """Converts images to arrays that ``imshow`` can display, using the same value range for all of them.

    Parameters
    ----------
    images : list[Any]
        Images (see :func:`_image_array` for the supported formats).

    Returns
    -------
    arrays : list[np.ndarray]
        HW or HWC arrays, with floats in [0, 1] or integers in [0, 255]. Floats are divided by 255 if any float
        image has values above 1, and clipped to [0, 1]; integers are clipped to [0, 255].
    """

    arrays = [_image_array(image) for image in images]
    floats = [array for array in arrays if np.issubdtype(array.dtype, np.floating)]
    scale = 255.0 if any(array.size and array.max() > 1.0 for array in floats) else 1.0
    displayable = []
    for array in arrays:
        if np.issubdtype(array.dtype, np.floating):
            array = np.clip(array / scale, 0.0, 1.0)
        elif array.dtype != np.uint8:
            array = np.clip(array, 0, 255).astype(np.uint8)
        displayable.append(array)
    return displayable


def _displayable_pair(images: list[Any]) -> list[np.ndarray | None]:
    """Converts the two images of a pair with a common value range (see :func:`_to_displayable_images`); if this
    fails, converts each image on its own, ``None`` for an image that cannot be converted.

    Parameters
    ----------
    images : list[Any]
        Images of the pair.

    Returns
    -------
    arrays : list[np.ndarray or None]
        Displayable arrays, ``None`` for images that cannot be converted.
    """

    try:
        return list(_to_displayable_images(images))
    except (TypeError, ValueError):
        arrays: list[np.ndarray | None] = []
        for image in images:
            try:
                arrays.append(_to_displayable_image(image))
            except (TypeError, ValueError):
                arrays.append(None)
        return arrays


def _show_image(ax: Any, array: np.ndarray | None, placeholder: str) -> bool:
    """Shows an image on matplotlib axes, or a placeholder if it cannot be shown.

    Parameters
    ----------
    ax : Any
        Matplotlib axes.
    array : np.ndarray or None
        Displayable array (see :func:`_to_displayable_images`), ``None`` if the image could not be converted.
    placeholder : str
        Text shown instead of an image that cannot be displayed.

    Returns
    -------
    shown : bool
        Whether the image was shown.
    """

    if array is not None:
        try:
            ax.imshow(array, cmap="gray" if array.ndim == 2 else None)
        except (TypeError, ValueError):
            ax.clear()
        else:
            return True
    ax.text(0.5, 0.5, placeholder, ha="center", va="center", fontsize=9, transform=ax.transAxes)
    return False


def _to_displayable_image(image: Any) -> np.ndarray:
    """Converts a single image to an array that ``imshow`` can display.

    Parameters
    ----------
    image : Any
        Image (see :func:`_image_array` for the supported formats).

    Returns
    -------
    array : np.ndarray
        See :func:`_to_displayable_images`.
    """

    return _to_displayable_images([image])[0]


def _markdown_cell(value: Any, max_length: int | None = None) -> str:
    """Returns a value as Markdown-safe text for a table cell or a title.

    Parameters
    ----------
    value : Any
        Value to show (converted with ``str``).
    max_length : int or None, default None
        Maximum number of characters kept (followed by "…"). If set to ``None``, the text is not truncated.

    Returns
    -------
    text : str
        The text, where new lines are replaced by spaces and backslashes and pipes are escaped (after
        truncation).
    """

    return _short_text(value, max_length).replace("\\", "\\\\").replace("|", "\\|")


def _short_text(value: Any, max_length: int | None = None) -> str:
    """Returns a value as single-line text, optionally truncated.

    Parameters
    ----------
    value : Any
        Value to show (converted with ``str``).
    max_length : int or None, default None
        Maximum number of characters kept (followed by "…"). If set to ``None``, the text is not truncated.

    Returns
    -------
    text : str
        The text, where new lines are replaced by spaces.
    """

    text = str(value).replace("\r\n", " ").replace("\n", " ").replace("\r", " ")
    if max_length is not None and len(text) > max_length:
        text = text[:max_length] + "…"
    return text


def _format_metric(value: Any) -> str:
    """Formats a metric value for a Markdown table.

    Parameters
    ----------
    value : Any
        Metric value, ``None`` if the metric is missing.

    Returns
    -------
    text : str
        Integers as is, other numbers with 4 significant digits, ``—`` if missing or not finite, other values
        as Markdown-safe text.
    """

    if value is None:
        return "—"
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, numbers.Integral):
        return str(int(value))
    if isinstance(value, numbers.Real):
        return "—" if not math.isfinite(value) else f"{value:.4g}"
    return _markdown_cell(value)
