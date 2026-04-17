# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

from pathlib import Path

import numpy as np

from paname.extraction_techniques.mia.base import AbstractMIA
from paname.metrics.mia import MIAResult
from paname.use_cases.base import PanameUseCase


## Run MIA


def run_mia_audit(
    use_case: PanameUseCase,
    mia_list: list[AbstractMIA],
    output_dir: Path,
    transductive: bool = False,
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
    transduvctive : bool
        Whether to run in transductive mode (only for shadow-model-based MIAs like LiRA/RMIA).
        In transductive mode, the Shadow Models are trained on the same dataset as the audit dataset.
    """

    # Build output directory
    output_dir.mkdir(parents=True, exist_ok=True)

    # Dataset & dataloader
    dataset_audit = use_case.audit_dataset_factory()
    dataset_calibration = use_case.calibration_dataset_factory() if use_case.calibration_dataset_factory else None
    dataloader_builder = use_case.dataloader_builder
    membership_audit = np.array(dataset_audit["membership"])

    # Run MIAs
    mia_results_dict = {}
    for mia in mia_list:
        if mia.requires_fitting and dataset_calibration is None:
            raise ValueError(
                f"{mia.__class__.__name__} requires fitting but the use case provides no calibration_dataset_factory."
            )
        if not transductive:
            # Non-transduvctive case: fit then predict
            if dataset_calibration is not None:
                mia.fit_mia(mia_dataset=dataset_calibration, dataloader_builder=dataloader_builder)
            mia_scores = mia.compute_mia_score(dataset_audit, dataloader_builder)
        else:
            # Transduvctive case: fit/predict at the same time if fitting is required, else just predict (e.g. score bases MIA)
            if mia.requires_fitting:
                mia_scores = mia.fit_compute_mia_score(dataset_audit, dataloader_builder)
            else:
                mia_scores = mia.compute_mia_score(dataset_audit, dataloader_builder)
        
        mia_results = MIAResult(membership_audit, mia_scores)
        mia_results_dict[mia.__class__.__name__] = mia_results

    return mia_results_dict
