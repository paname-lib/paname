# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

from __future__ import annotations

import logging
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

from paname.metrics.mia import DESCRIBE_METRICS, MIAResult


logger = logging.getLogger(name="paname")

sns.set_theme(style="whitegrid")

# DISCLAIMER: appended at the bottom of every generated report.
_DISCLAIMER_TEMPLATE = (
    "Rapport généré par PANAME v{version} (Build {commit}) officiel. "
    "Ce rapport est un outil d'aide à la décision technique et ne constitue pas "
    "une certification de conformité juridique délivrée par la CNIL."
)
# HEADER_LINE: short mention displayed right under the report title.
_HEADER_LINE_TEMPLATE = "Rapport généré par PANAME v{version} (Build {commit}) officiel."


def _get_paname_version() -> str:
    """Return the installed PANAME version, or ``"unknown"`` if unavailable."""
    try:
        return version("paname")
    except PackageNotFoundError:
        logger.warning("Could not retrieve Paname version because package metadata is unavailable")
        return "unknown"


def _get_commit() -> str:
    try:
        return check_output("git rev-parse HEAD", shell=True).decode("utf-8").strip()
    except CalledProcessError:
        logger.warning("Could not retrieve commit hash because git command failed")
    except FileNotFoundError:
        logger.warning("Could not retrieve commit hash because git is not installed or not found")
    except Exception as e:  # pylint: disable=broad-exception-caught
        # we do not want our method to fail here so we catch a broad exception
        logger.warning("Error attempting to retrieve commit hash: %s (%s)", str(e), type(e).__name__, exc_info=True)
    return "Could not retrieve"


def _get_header_line() -> str:
    """Compose the short PANAME header mention (version + build commit)."""
    return _HEADER_LINE_TEMPLATE.format(version=_get_paname_version(), commit=_get_commit())


def _get_disclaimer() -> str:
    """Compose the official PANAME / CNIL legal disclaimer appended to reports."""
    return _DISCLAIMER_TEMPLATE.format(version=_get_paname_version(), commit=_get_commit())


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
    title: str = "MIA Report",
    generated_by: str | None = "Entity name not specified",
    model_wrapper: str | None = "Model Wrapper not specified",
    target_model_name: str | None = "Target model not specified",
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
    title : str, default ``"MIA Report"``
        Heading used in the Markdown file.
    generated_by : str, default ``"Entity name not provided"``
        Name of the entity generating the report
    model_wrapper : str, default ``""``
        Model wrapper class used
    target_model_name : str, default ``""``
        Name of the target model class
    random_state : int or None, default None
        Random seed used across the experiment, for reproducibility
    Returns
    -------
    Path
        Path to the generated ``.md`` file.
    """
    report = _MIAReport(
        title=title,
        generated_by=generated_by,
        model_wrapper=model_wrapper,
        target_model_name=target_model_name,
        random_state=random_state,
        results=results,
    )
    return report.generate(output_dir=output_dir, filename=filename)


@dataclass
class _MIAReport:
    title: str = "MIA Report"
    generated_by: str | None = "Entity name not specified"
    model_wrapper: str | None = "Model Wrapper not specified"
    target_model_name: str | None = "Target model not specified"
    random_state: int | None = None
    results: dict[str, MIAResult] = field(default_factory=dict)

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

        execution_metadata = {
            "Used Paname commit": _get_commit(),
            "Report generation date": str(date.today()),
            "Random state": self.random_state or "Random state not specified",
        }

        def _get_audit_set_infos(results) -> str:
            if self.results:
                membership = next(iter(results.values())).results["membership"]
                n_members = sum(membership)
                n_non_members = len(membership) - n_members
                return f"{len(membership)} samples ({n_members} members / {n_non_members} non-members)"
            else:
                return "Unknown"

        use_case_metadata = {
            "Target model": self.target_model_name,
            "Model wrapper": self.model_wrapper,
            "Audit set": _get_audit_set_infos(self.results),
        }

        operator_metadata = {"Generated_by": self.generated_by}

        metadata = {
            "Operator Metadata": operator_metadata,
            "Execution Metadata": execution_metadata,
            "Use-case Metadata": use_case_metadata,
        }

        return metadata

    def _write_roc_figure(self, path: Path) -> None:

        fig, (ax_linear, ax_log) = plt.subplots(1, 2, figsize=(12, 5))

        for name, result in self.results.items():
            labels = np.array(result.results["membership"])
            scores = np.array(result.results["mia_scores"])
            fpr, tpr, _ = roc_curve(labels, scores)
            auc = result.metrics.get("AUC", float("nan"))
            se = result.standard_errors.get("AUC", float("nan"))
            ax_linear.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f}$\\pm${se:.3f})")
            ax_log.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f}$\\pm${se:.3f}))")
            # sns.lineplot(x=fpr, y=tpr, ax=ax_linear, label=f"{name} (AUC={auc:.3f})")
            # sns.lineplot(x=fpr, y=tpr, ax=ax_log, label=f"{name} (AUC={auc:.3f})")

        ax_linear.plot([0, 1], [0, 1], "k--", linewidth=0.8, label="Chance level")
        ax_linear.set_xlabel("False Positive Rate")
        ax_linear.set_ylabel("True Positive Rate")
        ax_linear.set_title("ROC Curve")
        ax_linear.legend()

        ax_log.set_xscale("log")
        ax_log.set_xlim(5e-5, 1)
        ax_log.set_yscale("log")
        ax_log.set_ylim(5e-5, 1)
        fpr_chance = np.logspace(-4, 0, 200)
        ax_log.plot(fpr_chance, fpr_chance, "k--", linewidth=0.8, label="Chance level")
        ax_log.axvline(1e-2, color="gray", linestyle="--", linewidth=0.8, label="FPR=1%")
        ax_log.axvline(1e-4, color="gray", linestyle=":", linewidth=0.8, label="FPR=0.01%")
        ax_log.set_xlabel("False Positive Rate (log scale)")
        ax_log.set_ylabel("True Positive Rate (log scale)")
        ax_log.set_title("ROC Curve (low-FPR zoom)")
        ax_log.legend()

        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)

    def _write_scores_figure(self, path: Path) -> None:

        n = len(self.results)
        fig, axes = plt.subplots(1, n, figsize=(5 * n, 4), squeeze=False)

        for ax, (name, result) in zip(axes[0], self.results.items(), strict=True):
            labels = np.array(result.results["membership"])
            scores = np.array(result.results["mia_scores"])
            label_names = np.where(labels == 1, "Member", "Non-Member")

            results_df = pd.DataFrame({"Membership": label_names, "mia_scores": scores})
            sns.histplot(results_df, x="mia_scores", bins=60, alpha=0.6, ax=ax, hue="Membership")

            ax.set_title(name)
            ax.set_xlabel("MIA Score")
            ax.set_ylabel("Count")

        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)

    def _write_markdown(self, path: Path, roc_filename: str, scores_filename: str) -> Path:
        lines = [f"# {self.title}", "", f"*{_get_header_line()}*", ""]

        # NOTE: include information on ShadowModelPool ?
        # if self.n_shadow_models is not None and self.shadow_population_size is not None:
        #     context["Shadow models"] = f"{self.n_shadow_models} models, population size {self.shadow_population_size}"

        lines += ["## Metadata", ""]
        for metadata_name, metadata_value in self._get_metadata().items():
            lines += [f"### {metadata_name}", ""]
            lines += ["| | |", "|---|---|"]
            for key, value in metadata_value.items():
                lines.append(f"| **{key}** | {value} |")
            lines.append("")

        # Metrics table
        lines += ["## Metrics", ""]
        lines += [
            "The standard error of each metric is reported in brackets. "
            r"\* (resp. \*\*) indicates significance at the 5% (resp. 1%) level.",
            "",
        ]
        metric_names = list(next(iter(self.results.values())).metrics.keys()) if self.results else []
        header = "| MIA | " + " | ".join(metric_names) + " |"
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
            lines.append(f"- **{metric_name}**: {DESCRIBE_METRICS[metric_name]}")
        lines.append("")

        # ROC curves
        lines += [
            "## ROC Curves",
            "",
            f"![ROC curves]({roc_filename})",
            "",
        ]

        # Score distributions
        lines += [
            "## Score Distributions",
            "",
            f"![Score distributions]({scores_filename})",
            "",
        ]

        # Official PANAME / CNIL legal disclaimer footer
        lines += ["---", "", _get_disclaimer(), ""]

        content = "\n".join(lines)
        path.write_text(content, encoding="utf-8")
        return path
