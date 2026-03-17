# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

"""Run MIA attacks on a zoo entry.

Usage examples:
    python scripts/run_mia.py synthetic-classification-rf --attacks loss shadow
    python scripts/run_mia.py gpt2-wikitext --attacks loss perplexity
    python scripts/run_mia.py --list
"""

import argparse
import json
import logging
import logging.config
import sys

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

AVAILABLE_ATTACKS = ("loss", "perplexity", "shadow")


def run_loss_mia(use_case: ZooEntry, model_wrapper: LossEstimator) -> MIAResult:
    mia_dataset = use_case.target_model_dataset
    dataloader_builder = use_case.dataloader_builder
    mia = LossMIA(model_wrapper)
    mia.fit_mia(mia_dataset, dataloader_builder)
    scores = mia.compute_mia_score(mia_dataset, dataloader_builder)
    return MIAResult(mia_dataset.membership, scores)


def run_perplexity_mia(use_case: ZooEntry, model_wrapper: LossEstimator) -> MIAResult:
    if not isinstance(model_wrapper, PerplexityEstimator):
        logger.error(
            f"Entry '{use_case.card.name}' does not support perplexity "
            f"(wrapper {type(model_wrapper).__name__} is not a PerplexityEstimator)."
        )
        sys.exit(1)
    mia_dataset = use_case.target_model_dataset
    dataloader_builder = use_case.dataloader_builder
    mia = PerplexityMIA(model_wrapper)
    mia.fit_mia(mia_dataset, dataloader_builder)
    scores = mia.compute_mia_score(mia_dataset, dataloader_builder)
    return MIAResult(mia_dataset.membership, scores)


def run_shadow_mia(use_case: ZooEntry, model_wrapper: LossEstimator) -> MIAResult:
    if use_case.train_shadow_fn is None:
        logger.error(f"Entry '{use_case.card.name}' has no train_shadow_fn defined. Cannot run shadow MIA.")
        sys.exit(1)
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


MIA_RUNNERS = {
    "loss": ("LossMIA", run_loss_mia),
    "perplexity": ("PerplexityMIA", run_perplexity_mia),
    "shadow": ("ShadowModelMIA", run_shadow_mia),
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run MIA attacks on a zoo entry.")
    parser.add_argument("entry", nargs="?", help="Zoo entry name.")
    parser.add_argument(
        "--mias",
        nargs="+",
        choices=AVAILABLE_ATTACKS,
        default=["loss"],
        help="MIA attacks to run (default: loss).",
    )
    parser.add_argument("--list", action="store_true", help="List available zoo entries.")
    parser.add_argument("--output-dir", default=OUTPUT_DIR, help=f"Output directory (default: {OUTPUT_DIR}).")
    args = parser.parse_args()

    if args.list:
        for name, entry in ZOO_ENTRIES.items():
            shadow = "yes" if entry.train_shadow_fn is not None else "no"
            print(f"  {name:<35s} {entry.card.modality:<10s} {entry.card.framework:<15s} shadow={shadow}")
        return

    if not args.entry:
        parser.print_help()
        sys.exit(1)

    if args.entry not in ZOO_ENTRIES:
        logger.error(f"Unknown entry '{args.entry}'. Use --list to see available entries.")
        sys.exit(1)

    use_case = ZOO_ENTRIES[args.entry]
    logger.info(f"Running use-case {use_case}")

    model_wrapper: LossEstimator = use_case.model_wrapper  # type: ignore
    mia_results_dict: dict[str, MIAResult] = {}

    for mia in args.mias:
        label, runner = MIA_RUNNERS[mia]
        result = runner(use_case, model_wrapper)
        logger.info(f"{label:<15s} — AUC: {result.metrics['AUC']:.3f}  TPR@1%: {result.metrics['TPR@1%']:.3f}")
        mia_results_dict[label] = result

    generate_mia_report(
        results=mia_results_dict,
        output_dir=args.output_dir,
        title=f"MIA Report — {use_case.card.name}",
        target_model_name=type(model_wrapper.model).__name__,  # type: ignore
    )
    logger.info(f"Report generated in {args.output_dir}")


if __name__ == "__main__":
    main()
