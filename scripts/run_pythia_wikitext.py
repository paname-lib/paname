# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

from pathlib import Path
from typing import Literal

import numpy as np
import tyro

from paname.extraction_techniques.mia.loss import LossMIA
from paname.extraction_techniques.mia.perplexity import PerplexityMIA
from paname.metrics.mia import MIAResult
from paname.reporting.report import generate_mia_report
from paname.use_cases.pythia70m_wikitext import PYTHIA70M_WIKITEXT


# TODO build a registry & type with Literal
MIAName = Literal["LOSS", "PERPLEXITY"]
PanameUseCaseName = Literal["PYTHIA70M_WIKITEXT"]
PANAME_USE_CASE_REGISTRY = {"PYTHIA70M_WIKITEXT": PYTHIA70M_WIKITEXT}
MIA_REGISTRY = {"LOSS": LossMIA, "PERPLEXITY": PerplexityMIA}  # NOTE: build runners too ?


def list_paname_use_cases() -> None:
    """List all available use cases and exit."""
    for use_case_name in PANAME_USE_CASE_REGISTRY:
        print(use_case_name)


def run_mia_audit(
    use_case_name: PanameUseCaseName,
    mias: tuple[MIAName, ...] = ("LOSS",),
    output_dir: Path = Path("scripts/reports/cli"),
) -> None:
    """Run Membership Inference Attacks (MIAs) on a given use case and generate a report.

    Parameters
    ----------
    use_case_name : PanameUseCaseName
        Name of the use case (e.g., "PYTHIA70M_WIKITEXT").
    mias : tuple[MIAName, ...], optional
        Tuple of MIA method names (keys in MIA_REGISTRY), by default ["LOSS"].
    output_dir : Path, optional
        Directory to save the report, by default Path("scripts/reports/cli").
    """

    # Build output directory
    output_dir.mkdir(parents=True, exist_ok=True)

    # Instantiate use_case
    use_case = PANAME_USE_CASE_REGISTRY[use_case_name]

    # Model
    target_model = use_case.target_model_factory()
    model_wrapper = use_case.model_wrapper(target_model, **use_case.model_wrapper_kwargs_factory())  # type: ignore

    # Dataset & dataloader
    dataset = use_case.target_model_dataset_factory()
    dataloader_builder = use_case.dataloader_builder
    membership_audit = np.array(dataset["membership"])

    # Run MIAs (no fit for now)
    mia_results_dict = {}
    for mia_name in mias:
        mia_class = MIA_REGISTRY[mia_name]
        mia = mia_class(model_wrapper)
        mia_scores = mia.compute_mia_score(dataset, dataloader_builder)
        mia_results = MIAResult(membership_audit, mia_scores)
        mia_results_dict[mia_name] = mia_results

    generate_mia_report(
        results=mia_results_dict,
        output_dir=output_dir,
        title=f"MIA Report — run {use_case_name} with mias {', '.join(mias) }",
        target_model_name=type(target_model).__name__,
    )


if __name__ == "__main__":
    tyro.extras.subcommand_cli_from_dict(
        {
            "list": list_paname_use_cases,
            "run-mia": run_mia_audit,
        }
    )
