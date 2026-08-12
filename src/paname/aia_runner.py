# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

#TO LAUNCH CSMIA ATTACK: uv run python scripts/run_aia.py run-aia --use-case-name TORCH_ADULT --aias CSMIA

from pathlib import Path

import numpy as np
from sklearn.metrics import classification_report

from paname.extraction_techniques.aia.base import AbstractAIA
from paname.use_case import PanameUseCase


def run_aia_audit(
    use_case: PanameUseCase,
    aia_list: list[AbstractAIA],
    output_dir: Path,
):
    """Run Attribute Inference Attacks (AIAs) on a given use case and generate a report.

    Parameters
    ----------
    use_case : PanameUseCase
        The use case defining the model, datasets, and dataloader.
    aia_list : list[AbstractAIA]
        List of AIA instances to run.
    output_dir : Path
        Directory to save the report.
    """

    # Build output directory
    output_dir.mkdir(parents=True, exist_ok=True)

    # Dataset & dataloader
    dataset_audit = use_case.audit_dataset_factory()
    dataset_calibration = use_case.calibration_dataset_factory() if use_case.calibration_dataset_factory else None
    dataloader_builder = use_case.dataloader_builder

    # Run AIAs
    aia_results_dict = {}
    for aia in aia_list:

        # Raises if fitting is needed but no dataset_calibration is provided
        if aia.requires_fitting and dataset_calibration is None:
            raise ValueError(
                f"{aia.__class__.__name__} requires fitting but the use case provides no calibration_dataset_factory."
            )

        # Perform fit_aia if a dataset_calibration is provided
        if dataset_calibration is not None:
            aia.fit_aia(aia_dataset=dataset_calibration, dataloader_builder=dataloader_builder)

        # Perform inference on the dataset_audit to get a aia (=membership) score for each sample
        aia_attribute = aia.compute_aia_attribute(dataset_audit, dataloader_builder)

        y = dataset_audit[dataset_audit.ds.columns[dataset_audit.sensitive_attributes[0]]].astype(int).to_numpy()

        #TODO: put the report in an other class + other metrics ?
        print(classification_report(y, aia_attribute))

        # marital_pred = np.load("./marital.pred.npy")
        # print(classification_report(y, marital_pred))

    return aia_results_dict
