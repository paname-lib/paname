# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

from pathlib import Path

import numpy as np

from paname.extraction_techniques.mia.base import AbstractMIA
from paname.io.dataset import MIADataset
from paname.metrics.mia import MIAResult
from paname.use_cases.base import PanameUseCase


def _any_cacheable_signal(mia_list: list[AbstractMIA]) -> bool:
    return any(ext.name is not None for mia in mia_list for ext in mia.cacheable_signals())


## Run MIA


def run_mia_audit(
    use_case: PanameUseCase,
    mia_list: list[AbstractMIA],
    output_dir: Path,
    precompute_signals: bool = True,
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

    # Optional signal precomputation: each MIA may declare cacheable signal
    # extractors via `cacheable_signals()`. We deduplicate by extractor name,
    # then run one Dataset.map per signal, attaching it as a column on the
    # audit dataset. Downstream `extractor.extract(wrapper, batch)` calls
    # short-circuit when the column is present in the batch. Disabled by
    # `precompute_signals=False` for debugging.
    if precompute_signals and mia_list and _any_cacheable_signal(mia_list):
        if use_case.model_revision is None or use_case.tokenizer_hash is None:
            # Skip precompute silently: without revision/tokenizer keying, cache
            # safety can't be guaranteed. Set both on PanameUseCase to opt in.
            pass
        else:
            seed = f"{use_case.target_model_name}|{use_case.model_revision}|{use_case.tokenizer_hash}"
            seen: set[str] = set()
            ds = dataset_audit.huggingface_dataset
            for mia in mia_list:
                for ext in mia.cacheable_signals():
                    if ext.name is None or ext.name in seen:
                        continue
                    seen.add(ext.name)
                    ds = ext.precompute(ds, mia._model_wrapper, fingerprint_seed=seed)
            dataset_audit = MIADataset(ds)

    # Run MIAs
    mia_results_dict = {}
    for mia in mia_list:
        if mia.requires_fitting and dataset_calibration is None:
            raise ValueError(
                f"{mia.__class__.__name__} requires fitting but the use case provides no calibration_dataset_factory."
            )
        if dataset_calibration is not None:
            mia.fit_mia(mia_dataset=dataset_calibration, dataloader_builder=dataloader_builder)
        mia_scores = mia.compute_mia_score(dataset_audit, dataloader_builder)
        mia_results = MIAResult(membership_audit, mia_scores)
        mia_results_dict[mia.__class__.__name__] = mia_results

    return mia_results_dict
