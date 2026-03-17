# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

"""Loss MIA and Shadow Model MIA on sklearn zoo entries."""

import json
import logging
import logging.config

from paname.config import env_config
from paname.extraction_techniques.mia.loss import LossMIA
from paname.extraction_techniques.mia.shokri2017 import ShadowAttackModelMIA
from paname.metrics.mia import MIAResult
from paname.reporting.report import generate_mia_report
from paname.signal_extraction.estimators.base import LossEstimator
from paname.signal_extraction.extractors import LossExtractor
from paname.zoo.entries import synthetic_classification_randomforest, synthetic_regression_randomforest


logging.config.dictConfig(json.loads(env_config.logging_conf_str))
logger = logging.getLogger(name="scripts")

OUTPUT_DIR = "scripts/reports/"

use_cases = [synthetic_regression_randomforest, synthetic_classification_randomforest]

if __name__ == "__main__":

    for use_case in use_cases:

        logger.info(f"Running use-case {use_case}")

        # Load required components from the zoo entry
        model_wrapper: LossEstimator = use_case.model_wrapper  # type: ignore
        target_model_dataset = use_case.target_model_dataset
        dataloader_builder = use_case.dataloader_builder
        shadow_model_pool = use_case.shadow_model_pool

        # Membership
        membership = target_model_dataset.membership

        # --- Run MIAs ---
        mia_results_dict = {}
        # Loss MIA
        loss_mia = LossMIA(model_wrapper)
        loss_mia.fit_mia(target_model_dataset, dataloader_builder)
        loss_scores = loss_mia.compute_mia_score(target_model_dataset, dataloader_builder)
        loss_results = MIAResult(membership, loss_scores)
        logger.info(
            f"LossMIA       — AUC: {loss_results.metrics['AUC']:.3f}  TPR@1%: {loss_results.metrics['TPR@1%']:.3f}"
        )
        mia_results_dict["LossMIA"] = loss_results

        # Shadow Model MIA on Loss
        shadow_mia = ShadowAttackModelMIA(
            estimator=model_wrapper,
            shadow_model_pool=shadow_model_pool,
            signal_extractor=LossExtractor(),
        )
        shadow_mia.fit_mia(target_model_dataset, dataloader_builder)
        shadow_scores = shadow_mia.compute_mia_score(target_model_dataset, dataloader_builder)
        shadow_results = MIAResult(membership, shadow_scores)
        logger.info(
            f"ShadowModelMIA — AUC: {shadow_results.metrics['AUC']:.3f}  TPR@1%: {shadow_results.metrics['TPR@1%']:.3f}"
        )
        mia_results_dict["ShadowModelMIA"] = shadow_results

        # --- Report Generation---
        generate_mia_report(
            results=mia_results_dict,
            output_dir=OUTPUT_DIR,
            title=f"MIA Report — {use_case.card.name}",
            target_model_name=type(model_wrapper.model).__name__,  # type: ignore
        )

        logger.info(f"Report generated in {OUTPUT_DIR}")
