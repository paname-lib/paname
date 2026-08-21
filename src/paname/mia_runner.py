# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

from pathlib import Path

from paname.extraction_techniques.mia.base import AbstractMIA
from paname.metrics.mia import MIAResult
from paname.use_case import PanameUseCase


def run_mia_audit(
    use_case: PanameUseCase,
    mia_list: list[AbstractMIA],
    output_dir: Path,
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
    """

    # Build output directory
    output_dir.mkdir(parents=True, exist_ok=True)

    # Dataset & dataloader
    dataset_audit = use_case.audit_dataset_factory()
    dataset_calibration = use_case.calibration_dataset_factory() if use_case.calibration_dataset_factory else None
    dataloader_builder = use_case.dataloader_builder
    membership_audit = dataset_audit.membership

    # Run MIAs
    mia_results_dict = {}
    for i, mia in enumerate(mia_list):
        # Raises if fitting is needed but no dataset_calibration is provided
        if mia.requires_fitting and dataset_calibration is None:
            raise ValueError(
                f"{mia.__class__.__name__} requires fitting but the use case provides no calibration_dataset_factory."
            )

        # Perform fit_mia if a dataset_calibration is provided
        if dataset_calibration is not None:
            mia.fit_mia(mia_dataset=dataset_calibration, dataloader_builder=dataloader_builder)

        # Perform inference on the dataset_audit to get a mia (=membership) score for each sample.
        # Per-batch scores are streamed to a memory-mapped file so the full score
        # vector does not have to fit in RAM for large audit datasets.
        score_path = output_dir / f"{i:02d}_{mia.__class__.__name__}.scores.dat"
        mia_scores = mia.compute_mia_score(dataset_audit, dataloader_builder, score_path=score_path)

        # Compute MIA metrics from ground truth (membership_audit: np.ndarray[bool])
        # & scores (mia_scores: np.ndarray[float])
        mia_results = MIAResult(membership_audit, mia_scores)
        mia_results_dict[mia.__class__.__name__] = mia_results

    return mia_results_dict
