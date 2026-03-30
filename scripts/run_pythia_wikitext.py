# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

from pathlib import Path

import numpy as np
import tyro

from paname.extraction_techniques.mia.loss import LossMIA
from paname.metrics.mia import MIAResult
from paname.reporting.report import generate_mia_report
from paname.use_cases.pythia70m_wikitext import PYTHIA70M_WIKITEXT


# TODO build a registry
PANAME_USE_CASE_REGISTRY = {"PYTHIA70M_WIKITEXT": PYTHIA70M_WIKITEXT}
MIA_REGISTRY = {"LOSS": LossMIA}  # NOTE: build runners too ?

OUTPUT_DIR = "output/cli"
MIA_LIST = [LossMIA]


def list_paname_use_cases() -> None:
    """List all available zoo entries with threat model and exit."""
    for use_case_name, _ in PANAME_USE_CASE_REGISTRY.items():
        print(use_case_name)


def run_mia_audit(use_case: str, mias: list[str] = ["LOSS"], output_dir: Path = Path("scripts/reports/cli")):

    # Instanciate use_case
    paname_use_case = PANAME_USE_CASE_REGISTRY[use_case]

    # Model
    target_model = paname_use_case.target_model_factory()
    model_wrapper = paname_use_case.model_wrapper(target_model, **paname_use_case.model_wrapper_kwargs_factory())

    # Dataset & dataloader
    dataset = paname_use_case.target_model_dataset_factory()
    dataloader_builder = paname_use_case.dataloader_builder
    membership_audit = np.array(dataset["membership"])

    # Run MIAs (no fit for now)
    mia_results_dict = {}
    for mia_class_name in mias:
        mia_class = MIA_REGISTRY[mia_class_name]
        mia = mia_class(model_wrapper)
        mia_scores = mia.compute_mia_score(dataset, dataloader_builder)
        mia_results = MIAResult(membership_audit, mia_scores)
        mia_results_dict[mia_class_name] = mia_results

    generate_mia_report(
        results=mia_results_dict,
        output_dir=output_dir,
        title=f"MIA Report — run {use_case} with mias {mias}",
        target_model_name=type(target_model).__name__,
    )


if __name__ == "__main__":

    tyro.extras.subcommand_cli_from_dict(
        {
            "list": list_paname_use_cases,
            "run_mia": run_mia_audit,
        }
    )
