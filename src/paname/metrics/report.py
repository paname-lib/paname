# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_curve

from paname.metrics.mia import MIAAttackResult


@dataclass
class MIAReport:
    title: str = "MIA Report"
    model_name: str | None = None
    n_members: int | None = None
    n_non_members: int | None = None
    n_audit_members: int | None = None
    n_audit_non_members: int | None = None
    n_shadow_models: int | None = None
    shadow_population_size: int | None = None
    _results: dict[str, MIAAttackResult] = field(default_factory=dict, init=False)

    def add(self, name: str, result: MIAAttackResult) -> None:
        """Accumulate attack results one by one."""
        self._results[name] = result

    def generate(self, output_dir: str | Path = ".", stem: str = "mia_report") -> Path:
        """Write {stem}.md + {stem}_roc.png + {stem}_scores.png to output_dir.

        Returns path to the .md file.
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        roc_filename = f"{stem}_roc.png"
        scores_filename = f"{stem}_scores.png"
        md_filename = f"{stem}.md"

        self._write_roc_figure(output_dir / roc_filename)
        self._write_scores_figure(output_dir / scores_filename)
        md_path = self._write_markdown(output_dir / md_filename, roc_filename, scores_filename)

        return md_path

    def _write_roc_figure(self, path: Path) -> None:
        import matplotlib.pyplot as plt
        import seaborn as sns

        sns.set_theme(style="whitegrid")
        fig, (ax_linear, ax_log) = plt.subplots(1, 2, figsize=(12, 5))

        for name, result in self._results.items():
            labels = np.array(result.results["membership"])
            scores = np.array(result.results["mia_scores"])
            fpr, tpr, _ = roc_curve(labels, scores)
            auc = result.metrics.get("AUC", float("nan"))
            sns.lineplot(x=fpr, y=tpr, ax=ax_linear, label=f"{name} (AUC={auc:.3f})")
            sns.lineplot(x=fpr, y=tpr, ax=ax_log, label=f"{name} (AUC={auc:.3f})")

        ax_linear.plot([0, 1], [0, 1], "k--", linewidth=0.8, label="Chance level")
        ax_linear.set_xlabel("False Positive Rate")
        ax_linear.set_ylabel("True Positive Rate")
        ax_linear.set_title("ROC Curve")
        ax_linear.legend()

        ax_log.set_xscale("log")
        ax_log.set_xlim(5e-5, 1)
        fpr_chance = np.logspace(-4, 0, 200)
        ax_log.plot(fpr_chance, fpr_chance, "k--", linewidth=0.8, label="Chance level")
        ax_log.axvline(1e-2, color="gray", linestyle="--", linewidth=0.8, label="FPR=1%")
        ax_log.axvline(1e-4, color="gray", linestyle=":", linewidth=0.8, label="FPR=0.01%")
        ax_log.set_xlabel("False Positive Rate (log scale)")
        ax_log.set_ylabel("True Positive Rate")
        ax_log.set_title("ROC Curve (low-FPR zoom)")
        ax_log.legend()

        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)

    def _write_scores_figure(self, path: Path) -> None:
        import matplotlib.pyplot as plt
        import seaborn as sns

        sns.set_theme(style="whitegrid")
        n = len(self._results)
        fig, axes = plt.subplots(1, n, figsize=(5 * n, 4), squeeze=False)

        for ax, (name, result) in zip(axes[0], self._results.items()):
            labels = np.array(result.results["membership"])
            scores = np.array(result.results["mia_scores"])
            sns.histplot(scores[labels == 1], bins=30, alpha=0.6, label="Members", ax=ax)
            sns.histplot(scores[labels == 0], bins=30, alpha=0.6, label="Non-members", ax=ax)
            ax.set_title(name)
            ax.set_xlabel("MIA Score")
            ax.set_ylabel("Count")
            ax.legend()

        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)

    def _write_markdown(self, path: Path, roc_filename: str, scores_filename: str) -> Path:
        lines = [f"# {self.title}", ""]

        # Context table (built from structured fields)
        context: dict[str, str] = {}
        if self.model_name is not None:
            context["Target model"] = self.model_name
        if self.n_members is not None and self.n_non_members is not None:
            context["Dataset"] = (
                f"{self.n_members + self.n_non_members} samples ({self.n_members} members / "
                f"{self.n_non_members} non-members)"
            )
        if self.n_audit_members is not None and self.n_audit_non_members is not None:
            context["Audit set"] = (
                f"{self.n_audit_members + self.n_audit_non_members} samples ({self.n_audit_members} members "
                f"/ {self.n_audit_non_members} non-members)"
            )
        if self.n_shadow_models is not None and self.shadow_population_size is not None:
            context["Shadow models"] = f"{self.n_shadow_models} models, population size {self.shadow_population_size}"
        if context:
            lines += ["## Context", ""]
            lines += ["| | |", "|---|---|"]
            for key, value in context.items():
                lines.append(f"| **{key}** | {value} |")
            lines.append("")

        # Metrics table
        lines += ["## Metrics", ""]
        metric_names = list(next(iter(self._results.values())).metrics.keys()) if self._results else []
        header = "| Attack | " + " | ".join(metric_names) + " |"
        separator = "|" + "|".join("--------" for _ in range(1 + len(metric_names))) + "|"
        lines += [header, separator]
        for name, result in self._results.items():
            values = " | ".join(f"{result.metrics[m]:.4f}" for m in metric_names)
            lines.append(f"| {name} | {values} |")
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

        content = "\n".join(lines)
        path.write_text(content, encoding="utf-8")
        return path
