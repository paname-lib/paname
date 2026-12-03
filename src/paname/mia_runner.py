# SPDX-FileCopyrightText: 2026 PANAME Consortium (ANSSI, CNIL, Inria and PEReN)
#
# SPDX-License-Identifier: MIT

"""High-level driver for running MIA audits on a use case.

This module provides :func:`run_mia_audit`, which orchestrates a full membership
inference audit: it loads the audit and calibration datasets from a use case,
runs each provided attack (fitting it when required), scores the audit dataset,
and collects the per-attack :class:`~paname.metrics.mia.MIAResult` metrics.
"""

import logging
from collections.abc import Sequence
from pathlib import Path
from time import perf_counter

from paname.extraction_techniques.mia.base import AbstractMIA, SignalBasedAbstractMIA
from paname.metrics.mia import MIAResult
from paname.use_case import PanameUseCase


logger = logging.getLogger(__name__)


def run_mia_audit(
    use_case: PanameUseCase,
    mia_list: list[AbstractMIA | SignalBasedAbstractMIA],
    output_dir: Path,
    tpr_fprs: Sequence[float] | None = None,
) -> dict[str, MIAResult]:
    """Run Membership Inference Attacks (MIAs) on a given use case and generate a report.

    Parameters
    ----------
    use_case : PanameUseCase
        The use case defining the model, datasets, and dataloader.
    mia_list : list[AbstractMIA]
        List of MIA instances to run.
    output_dir : Path
        Directory to save the report.
    tpr_fprs : sequence of floats, default=None
        False positive rates at which the TPR metrics of :class:`MIAResult` are computed.
        If set to ``None``, the defaults of :class:`MIAResult` are used.
    """

    started = perf_counter()
    logger.info(
        "Starting audit for use case %s, model %s, with %s attacks",
        use_case.name,
        use_case.target_model_name,
        len(mia_list),
    )

    # Build output directory
    output_dir.mkdir(parents=True, exist_ok=True)

    # Dataset & dataloader
    logger.info("Loading audit and calibration datasets")
    dataset_audit = use_case.audit_dataset_factory()
    dataset_calibration = use_case.calibration_dataset_factory() if use_case.calibration_dataset_factory else None
    dataloader_builder = use_case.dataloader_builder
    membership_audit = dataset_audit.membership
    logger.debug("Audit dataset loaded: %s samples", len(membership_audit))

    # Run MIAs
    mia_results_dict = {}
    for mia in mia_list:
        attack_name = mia.__class__.__name__
        attack_started = perf_counter()
        logger.info("Starting attack %s", attack_name)
        # Raises if fitting is needed but no dataset_calibration is provided
        if mia.requires_fitting and dataset_calibration is None:
            raise ValueError(
                f"{mia.__class__.__name__} requires fitting but the use case provides no calibration_dataset_factory."
            )

        # Perform fit_mia if a dataset_calibration is provided
        if dataset_calibration is not None:
            logger.info("Fitting attack %s", attack_name)
            mia.fit_mia(mia_dataset=dataset_calibration, dataloader_builder=dataloader_builder)

        # Perform inference on the dataset_audit to get a mia (=membership) score for each sample
        logger.info("Scoring attack %s", attack_name)
        mia_scores = mia.compute_mia_score(dataset_audit, dataloader_builder)

        # Compute MIA metrics from ground truth (membership_audit: list[bool]) & scores (mia_scores: list[float])
        logger.debug("Computing metrics for attack %s", attack_name)
        mia_results = MIAResult(membership_audit, mia_scores, tpr_fprs=tpr_fprs)
        mia_results_dict[attack_name] = mia_results
        logger.info("Completed attack %s in %.2f seconds", attack_name, perf_counter() - attack_started)

    logger.info(
        "Completed audit for use case %s, model %s, in %.2f seconds",
        use_case.name,
        use_case.target_model_name,
        perf_counter() - started,
    )
    return mia_results_dict
