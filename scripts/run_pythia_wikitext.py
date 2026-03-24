# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

from paname.extraction_techniques.mia.loss import LossMIA

# from paname.extraction_techniques.mia.perplexity import PerplexityMIA
from paname.use_cases.pythia70m_wikitext import PYTHIA70M_WIKITEXT


def run_mia_audit(use_case):

    # Model
    target_model = use_case.target_model_factory()
    model_wrapper = use_case.model_wrapper(target_model, **use_case.model_wrapper_kwargs_factory())

    # Dataset & dataloader
    dataset = use_case.target_model_dataset_factory()
    dataloader_builder = use_case.dataloader_builder

    # Run MIAs (no fit for now)
    for mia_class in [LossMIA]:  # PerplexityMIA):
        mia = mia_class(model_wrapper)
        mia_scores = mia.compute_mia_score(dataset, dataloader_builder)
        print(mia_class.__name__, mia_scores)


if __name__ == "__main__":
    run_mia_audit(PYTHIA70M_WIKITEXT)
