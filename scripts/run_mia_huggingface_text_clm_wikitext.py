# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

"""Loss & Perplexity MIA on WikiText-2 + GPT-2 using the zoo entry."""

from paname.extraction_techniques.mia.loss import LossMIA
from paname.extraction_techniques.mia.perplexity import PerplexityMIA
from paname.metrics.mia import MIAResult
from paname.reporting.report import generate_mia_report
from paname.signal_extraction.estimators.base import LossEstimator
from paname.zoo.entries.gpt2_wikitext_clm import gpt2_wikitext
from paname.zoo.entries.gpt2_imdb_clm import gpt2_imdb_clm


OUTPUT_DIR = "scripts/reports/"

use_cases = [gpt2_wikitext, gpt2_imdb_clm]

if __name__ == "__main__":

    use_case = use_cases[0]

    # --- Use-case : Everything comes from the zoo entry ---
    model_wrapper: LossEstimator = use_case.model_wrapper  # type: ignore
    mia_dataset = use_case.target_model_dataset
    dataloader_builder = use_case.dataloader_builder

    # membership
    membership = mia_dataset.membership

    # --- Run MIAs ---
    mia_results_dict = {}

    # Loss MIA
    loss_mia = LossMIA(model_wrapper)
    loss_mia.fit_mia(mia_dataset, dataloader_builder)
    loss_scores = loss_mia.compute_mia_score(mia_dataset, dataloader_builder)
    loss_results = MIAResult(membership, loss_scores)
    print(f"LossMIA        — AUC: {loss_results.metrics['AUC']:.3f}  TPR@1%: {loss_results.metrics['TPR@1%']:.3f}")
    mia_results_dict["LossMIA"] = loss_results

    # Perplexity MIA
    perplexity_mia = PerplexityMIA(model_wrapper)  # type: ignore
    perplexity_mia.fit_mia(mia_dataset, dataloader_builder)
    perplexity_scores = perplexity_mia.compute_mia_score(mia_dataset, dataloader_builder)
    perplexity_results = MIAResult(membership, perplexity_scores)
    print(f"PerplexityMIA  — AUC: {perplexity_results.metrics['AUC']:.3f}  TPR@1%: {perplexity_results.metrics['TPR@1%']:.3f}")
    mia_results_dict["PerplexityMIA"] = perplexity_results

    # --- Report Generation---
    generate_mia_report(
        results={mia_name: mia_results_dict[mia_name] for mia_name in mia_results_dict},
        output_dir=OUTPUT_DIR,
        title=f"MIA Report — {use_case.card.name}",
        target_model_name=type(model_wrapper.model).__name__,  # type: ignore
    )
