# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

import numpy as np

from paname.extraction_techniques.mia.loss import LossMIA
from paname.metrics.mia import MIAResult
from paname.reporting.report import generate_mia_report
from paname.use_cases.pythia70m_wikitext import PYTHIA70M_WIKITEXT


OUTPUT_DIR = "output/cli"
MIA_LIST = [LossMIA]


def run_mia_audit(use_case, mia_list, output_dir):

    # Model
    target_model = use_case.target_model_factory()
    model_wrapper = use_case.model_wrapper(target_model, **use_case.model_wrapper_kwargs_factory())

    # Dataset & dataloader
    dataset = use_case.target_model_dataset_factory()
    dataloader_builder = use_case.dataloader_builder
    membership_audit = np.array(dataset["membership"])

    # Run MIAs (no fit for now)
    mia_results_dict = {}
    for mia_class in mia_list:
        mia = mia_class(model_wrapper)
        mia_scores = mia.compute_mia_score(dataset, dataloader_builder)
        mia_results = MIAResult(membership_audit, mia_scores)
        mia_results_dict[mia_class.__name__] = mia_results

    generate_mia_report(
        results=mia_results_dict,
        output_dir=output_dir,
        title=f"MIA Report — run {use_case} with mias {mia_list}",
        target_model_name=type(target_model).__name__,
    )


if __name__ == "__main__":
    run_mia_audit(PYTHIA70M_WIKITEXT, MIA_LIST, OUTPUT_DIR)
