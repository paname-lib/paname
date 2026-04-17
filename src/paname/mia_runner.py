# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

from pathlib import Path

import numpy as np

from paname.extraction_techniques.mia.abstract_onoff_shadow_mia import AbstractONOFFShadowMIA
from paname.extraction_techniques.mia.base import AbstractMIA
from paname.metrics.mia import MIAResult
from paname.use_cases.base import PanameUseCase


## Run MIA


def run_mia_audit(
    use_case: PanameUseCase,
    mia_list: list[AbstractMIA],
    output_dir: Path,
) -> dict[str, MIAResult]:
    """Run Membership Inference Attacks (MIAs) on a given use case and generate a report.

    Transductive vs holdout execution is read from ``use_case.shadow_training_mode``.
    In transductive mode, shadow models were trained on the audit dataset itself, so
    fitting and scoring happen together via ``fit_compute_mia_score``.

    Parameters
    ----------
    use_case : PanameUseCase
        The use case defining the model, datasets, and dataloader.
    mia_list : list[AbstractMIA]
        List of MIA instances to run.
    output_dir : Path
        Directory to save the report.
    """
    transductive = use_case.shadow_training_mode == "transductive"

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
            # Non-transductive case: fit then predict
            if dataset_calibration is not None:
                mia.fit_mia(mia_dataset=dataset_calibration, dataloader_builder=dataloader_builder)
            mia_scores = mia.compute_mia_score(dataset_audit, dataloader_builder)
        else:
            # Transductive case: fit and score in one pass for shadow-likelihood MIAs
            # (LiRA/RMIA); score-only MIAs fall back to plain compute_mia_score.
            if isinstance(mia, AbstractONOFFShadowMIA):
                onoff_mia: AbstractONOFFShadowMIA = mia
                mia_scores = onoff_mia.fit_compute_mia_score(dataset_audit, dataloader_builder)
            else:
                mia_scores = mia.compute_mia_score(dataset_audit, dataloader_builder)
        
        mia_results = MIAResult(membership_audit, mia_scores)
        mia_results_dict[mia.__class__.__name__] = mia_results

    return mia_results_dict
