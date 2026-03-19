# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

"""Run MIA attacks on a zoo entry.

Usage examples:
    uv run python scripts/run_mia.py synthetic-classification-rf --mias loss shadow
    python scripts/run_mia.py gpt2-wikitext --mias loss perplexity
    python scripts/run_mia.py --list
"""


import json
import logging
import logging.config
import sys
from enum import Enum
from pathlib import Path

import tyro

from paname.config import env_config
from paname.extraction_techniques.mia.loss import LossMIA
from paname.extraction_techniques.mia.perplexity import PerplexityMIA
from paname.extraction_techniques.mia.shokri2017 import ShadowAttackModelMIA
from paname.metrics.mia import MIAResult
from paname.reporting.report import generate_mia_report
from paname.signal_extraction.estimators.base import LossEstimator, PerplexityEstimator
from paname.signal_extraction.extractors import LossExtractor
from paname.zoo.base import ZooEntry
from paname.zoo.entries import ZOO_ENTRIES


logging.config.dictConfig(json.loads(env_config.logging_conf_str))
logger = logging.getLogger(name="scripts")

OUTPUT_DIR = "scripts/reports/"


def run_loss_mia(use_case: ZooEntry, model_wrapper: LossEstimator) -> MIAResult:
    mia_dataset = use_case.target_model_dataset
    dataloader_builder = use_case.dataloader_builder
    mia = LossMIA(model_wrapper)
    mia.fit_mia(mia_dataset, dataloader_builder)
    scores = mia.compute_mia_score(mia_dataset, dataloader_builder)
    return MIAResult(mia_dataset.membership, scores)


def run_perplexity_mia(use_case: ZooEntry, model_wrapper: PerplexityEstimator) -> MIAResult:
    mia_dataset = use_case.target_model_dataset
    dataloader_builder = use_case.dataloader_builder
    mia = PerplexityMIA(model_wrapper)
    mia.fit_mia(mia_dataset, dataloader_builder)
    scores = mia.compute_mia_score(mia_dataset, dataloader_builder)
    return MIAResult(mia_dataset.membership, scores)


def run_shadow_mia(use_case: ZooEntry, model_wrapper: LossEstimator) -> MIAResult:

    assert use_case.train_shadow_fn is not None

    mia_dataset = use_case.target_model_dataset
    dataloader_builder = use_case.dataloader_builder
    shadow_mia = ShadowAttackModelMIA(
        estimator=model_wrapper,
        shadow_model_pool=use_case.shadow_model_pool,
        signal_extractor=LossExtractor(),
    )
    shadow_mia.fit_mia(mia_dataset, dataloader_builder)
    scores = shadow_mia.compute_mia_score(mia_dataset, dataloader_builder)
    return MIAResult(mia_dataset.membership, scores)


# Possible attacks #TODO registry
class MiaAttack(Enum):
    LOSS = "loss"
    PERPLEXITY = "perplexity"
    SHADOW = "shadow"


# MIA runners # TODO factorize this elsewhere ?
MIA_RUNNERS = {
    MiaAttack.LOSS: ("LossMIA", run_loss_mia),
    MiaAttack.PERPLEXITY: ("PerplexityMIA", run_perplexity_mia),
    MiaAttack.SHADOW: ("ShadowModelMIA", run_shadow_mia),
}


# --list subcommand : list all the zoo entries with associated threat models
def list_entries() -> None:
    """List all available zoo entries with threat model and exit."""
    for name, entry in ZOO_ENTRIES.items():
        shadow = "yes" if entry.train_shadow_fn is not None else "no"
        print(f"  {name:<35s} {entry.card.modality:<10s} {entry.card.framework:<15s} shadow={shadow}")


# Run
def run_mia(
    entry: str,
    *,
    mias: list[MiaAttack] = [MiaAttack.LOSS],
    output_dir: Path = Path("scripts/reports/"),
) -> None:
    """Run MIA attacks on a specific zoo entry.

    Args:
        entry: Zoo entry name to run (e.g. 'gpt2-wikitext').
        mias: List of MIA attacks to run.
        output_dir: Output directory for the generated reports.
    """

    # Checks
    if entry not in ZOO_ENTRIES:
        logger.error(f"Unknown entry '{entry}'. Run 'python scripts/run_mia.py list' to see available entries.")
        sys.exit(1)

    # Load the associated use-case from zoo
    use_case = ZOO_ENTRIES[entry]
    model_wrapper = use_case.load_model_wrapper(use_case.load_target_model())

    # Run MIAs on use-case
    logger.info(f"Running use-case {use_case}")
    mia_results_dict = {}
    for attack_enum in mias:
        label, runner = MIA_RUNNERS[attack_enum]
        result = runner(use_case, model_wrapper)
        logger.info(f"{label:<15s} — AUC: {result.metrics['AUC']:.3f}  TPR@1%: {result.metrics['TPR@1%']:.3f}")
        mia_results_dict[label] = result

    # Generate report
    generate_mia_report(
        results=mia_results_dict,
        output_dir=output_dir,
        title=f"MIA Report — {use_case.card.name}",
        target_model_name=use_case.card.name,
    )
    logger.info(f"Report generated in {output_dir}")


if __name__ == "__main__":
    tyro.extras.subcommand_cli_from_dict(
        {
            "list": list_entries,
            "run": run_mia,
        }
    )
