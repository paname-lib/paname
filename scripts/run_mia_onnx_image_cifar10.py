# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

"""Loss MIA on CIFAR-10 + MobileNetV3-Small (ONNX) using the zoo entry."""

import json
import logging
import logging.config

from paname.config import env_config
from paname.extraction_techniques.mia.loss import LossMIA
from paname.metrics.mia import MIAResult
from paname.reporting.report import generate_mia_report
from paname.signal_extraction.estimators.base import LossEstimator
from paname.zoo.entries.cifar10_mobilenet_onnx import cifar10_mobilenet_onnx

logging.config.dictConfig(json.loads(env_config.logging_conf_str))
logger = logging.getLogger(name="scripts")

OUTPUT_DIR = "scripts/reports/"

if __name__ == "__main__":

    # --- Use-case : Everything comes from the zoo entry ---
    use_case = cifar10_mobilenet_onnx

    logger.info(f"Running use-case {use_case}")
    model_wrapper: LossEstimator = use_case.model_wrapper  # type: ignore
    mia_dataset = use_case.target_model_dataset
    dataloader_builder = use_case.dataloader_builder

    # membership
    membership = mia_dataset.membership

    # --- Run MIAs ---
    mia_results_dict = {}
    # Run attack
    mia = LossMIA(model_wrapper)  # type: ignore
    mia.fit_mia(mia_dataset, dataloader_builder)
    mia_scores = mia.compute_mia_score(mia_dataset, dataloader_builder)
    # Results
    mia_results = MIAResult(membership, mia_scores)
    logger.info(f"AUC: {mia_results.metrics['AUC']:.3f}")
    logger.info(f"TPR@1%: {mia_results.metrics['TPR@1%']:.3f}")
    mia_results_dict["LossMIA"] = mia_results

    # --- Report Generation---
    generate_mia_report(
        results={mia_name: mia_results_dict[mia_name] for mia_name in mia_results_dict},
        output_dir=OUTPUT_DIR,
        title=f"MIA Report — {use_case.card.name}",
        target_model_name="MobileNetV3-Small (ONNX)",
    )

    logger.info(f"Report generated in {OUTPUT_DIR}")
