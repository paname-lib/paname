# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from datetime import date
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from subprocess import CalledProcessError, check_output

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import roc_curve

from paname.metrics.mia import MIAResult
from paname.reporting.lang import LEXICON, Lexicon


try:
    from IPython.display import Image, Markdown, display
except ImportError:
    Image = Markdown = display = None

logger = logging.getLogger(__name__)

sns.set_theme(style="whitegrid")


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


def _make_metrics_string(value: float, std_error: float, p_value: float) -> str:
    """Generate a Markdown string from a metric's value, standard error, and p-value.
    The generated string has the following format: {value}[*[*]] ({std_error}), where one asterisk means that
    the p-value is below 5% and two asterisks mean that it is below 1%.

    Parameters
    ----------
    value : float
        Value of the metric.
    std_error : float
        Standard error of the metric.
    p_value : float
        P-value of a significance test applied to the metric.

    Returns
    -------
    string : str
        Formatted string generated from the inputs.
    """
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

    Writes ``{filename}.md``, ``{filename}_roc.png``, and ``{filename}_scores.png``
    into *output_dir*.

    Parameters
    ----------
    results : dict[str, MIAResult]
        Mapping from attack name to its :class:`MIAResult`.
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
    report = _MIAReport(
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
class _MIAReport:
    title: str | None = None
    language: str = "en"
    generated_by: str | None = None
    model_wrapper: str | None = None
    target_model_name: str | None = None
    random_state: int | None = None
    results: dict[str, MIAResult] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.language not in LEXICON:
            raise ValueError(f"Unsupported report language {self.language!r}, available: {sorted(LEXICON)}")
        self.lexicon = LEXICON[self.language]
        self.title = self.title or self.lexicon.default_title
        self.generated_by = self.generated_by or self.lexicon.default_generated_by
        self.model_wrapper = self.model_wrapper or self.lexicon.default_model_wrapper
        self.target_model_name = self.target_model_name or self.lexicon.default_target_model_name

    def generate(self, output_dir: str | Path = ".", filename: str = "mia_report") -> Path:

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
            lex.random_state: self.random_state or lex.random_state_unspecified,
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
        ax_log.axvline(1e-2, color="gray", linestyle="--", linewidth=0.8, label=lex.fpr_1_percent)
        ax_log.axvline(1e-4, color="gray", linestyle=":", linewidth=0.8, label=lex.fpr_0_01_percent)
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
                _make_metrics_string(result.metrics[m], result.standard_errors[m], result.p_values[m])
                for m in metric_names
            )
            lines.append(f"| {name} | {values} |")
        lines.append("")
        for metric_name in metric_names:
            lines.append(f"- **{metric_name}**: {lex.metric_descriptions[metric_name]}")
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
