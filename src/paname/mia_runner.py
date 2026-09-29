# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

from pathlib import Path

import numpy as np

from paname.extraction_techniques.mia.base import AbstractMIA, validate_signal_requirements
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
    membership_audit = np.array(dataset_audit["membership"])

    # Run MIAs
    mia_results_dict = {}
    for mia in mia_list:

        # Raises if fitting is needed but no dataset_calibration is provided
        if mia.requires_fitting and dataset_calibration is None:
            raise ValueError(
                f"{mia.__class__.__name__} requires fitting but the use case provides no calibration_dataset_factory."
            )

        # Perform fit_mia if a dataset_calibration is provided
        if dataset_calibration is not None:
            mia.fit_mia(mia_dataset=dataset_calibration, dataloader_builder=dataloader_builder)

        # Perform inference on the dataset_audit to get a mia (=membership) score for each sample
        mia_scores = mia.compute_mia_score(dataset_audit, dataloader_builder)

        # Compute MIA metrics from ground truth (membership_audit: list[bool]) & scores (mia_scores: list[float])
        mia_results = MIAResult(membership_audit, mia_scores)
        mia_results_dict[mia.__class__.__name__] = mia_results

    return mia_results_dict

def run_mia_audit_from_signals(
    mia_list: list[AbstractMIA],
    signals_by_mia: dict[str, dict[str, np.ndarray]],
    membership: np.ndarray,
    output_dir: Path,
) -> dict[str, MIAResult]:
    """Score pre-fitted MIAs from externally computed signals. No model access.

    Each MIA is looked up by ``type(mia).__name__`` in ``signals_by_mia`` and scored
    via ``mia.compute_mia_score_from_signals(**signals)``. This is the signal-only twin
    of :func:`run_mia_audit` for users who already hold the precomputed signals and
    must not touch the model wrappers.

    Parameters
    ----------
    mia_list : list[AbstractMIA]
        MIAs to score. Stateful MIAs (``requires_fitting = True``) must already be
        fitted; only the scoring pass is signal-driven.
    signals_by_mia : dict[str, dict[str, np.ndarray]]
        Precomputed signals keyed by MIA class name (``type(mia).__name__``), then by
        the parameter names declared in ``mia.signal_requirements``.
    membership : np.ndarray
        Ground-truth membership labels used to build :class:`MIAResult`.
    output_dir : Path
        Directory in which to save the report.

    Returns
    -------
    mia_results : dict[str, MIAResult]
        MIA results keyed by MIA class name, matching :func:`run_mia_audit`.

    Raises
    ------
    ValueError
        If an MIA does not support signal scoring, if its signals are missing, or if
        extra unexpected keys are provided.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    mia_results_dict: dict[str, MIAResult] = {}
    for mia in mia_list:
        name = type(mia).__name__

        if not mia.supports_signal_scoring:
            raise ValueError(f"{name} does not support scoring from precomputed signals.")
        validate_signal_requirements(mia)

        if name not in signals_by_mia:
            raise ValueError(f"No signals provided for {name}.")
        signals = signals_by_mia[name]

        missing = set(mia.signal_requirements) - set(signals)
        if missing:
            raise ValueError(f"{name}: missing signals {sorted(missing)}.")
        extra = set(signals) - set(mia.signal_requirements)
        if extra:
            raise ValueError(f"{name}: unexpected extra signals {sorted(extra)}.")

        mia_scores = mia.compute_mia_score_from_signals(**signals)
        mia_results_dict[name] = MIAResult(membership, mia_scores)

    return mia_results_dict
