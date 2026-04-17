# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense
"""Generic helpers for building MIA use cases from OpenML tasks and runs."""

import logging
from typing import Any, Optional

import numpy as np
import openml
import openml.tasks
import pandas as pd
from openml.runs import initialize_model_from_run
from sklearn.preprocessing import LabelEncoder

from paname.io.dataset import MIADataset
from paname.signal_extraction.model_wrappers.sklearn import ScikitClassifierWrapper
from paname.use_cases.base import PanameUseCase, ShadowTrainingMode
from paname.use_cases.sklearn_helpers import build_mia_dataset_from_x_y_membership, build_sklearn_use_case


logger = logging.getLogger("paname")


def _build_raw_openml_mia_dataset(
    task_id: int,
    fold: int = 0,
    repeat: int = 0,
) -> MIADataset:
    """Build an MIADataset from an OpenML task using its actual train/test split.

    Training samples become members, test samples become non-members.
    We return the raw DataFrames (without hardcoding a preprocessor) so that the
    native OpenML Pipeline can dynamically execute its own preprocessing steps.
    """
    # Download dataset as a DataFrame (to retain column names for ColumnTransformers)
    task = openml.tasks.get_task(task_id, download_splits=True)
    dataset = task.get_dataset()
    # X, y, _, _ = dataset.get_data(dataset_format="dataframe", target=task.target_name)
    X, y, _, _ = dataset.get_data(target=task.target_name)

    # We only encode `y` here because metric trackers usually require numerical labels
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)

    # Do Split
    train_idx, test_idx = task.get_train_test_split_indices(fold=fold, repeat=repeat)

    # Preserve DataFrame structure
    if hasattr(X, "iloc"):
        X_all = pd.concat([X.iloc[train_idx], X.iloc[test_idx]], axis=0).reset_index(drop=True)
    else:
        # Fallback if it's not a DataFrame, wrap it in one to guarantee string column names
        X_all = pd.DataFrame(np.vstack([X[train_idx], X[test_idx]]))

    X_all.columns = X_all.columns.astype(str)
    y_all = np.hstack([y_encoded[train_idx], y_encoded[test_idx]])
    membership = [True] * len(train_idx) + [False] * len(test_idx)

    logger.info(
        f"OpenML task {task_id}: {len(train_idx)} members, {len(test_idx)} non-members"
        f" (fold={fold}, repeat={repeat})"
    )

    x_records = X_all.to_dict(orient="records")

    from datasets import Dataset

    hf_dataset = Dataset.from_dict({"x": x_records, "y": y_all, "membership": membership})

    from paname.io.dataset import MIADataset

    return MIADataset(hf_dataset)

    """
    from datasets import Dataset
    Dataset.from_dict({"X": X_all.to_numpy(), "y": y_all, "membership": membership})
    Dataset.from_pandas(X_all)
    return build_mia_dataset_from_x_y_membership(X_all.to_numpy(), y_all, membership)
    """


def build_openml_use_case_from_run(
    run_id: int,
    fold: int = 0,
    repeat: int = 0,
    n_shadow_models: int = 6,
    shadow_training_mode: ShadowTrainingMode = "holdout",
    random_state: int = 0,
    strict_version: bool = False,
) -> PanameUseCase:
    """Build a MIA use case from an OpenML run ID.

    Reconstructs the FULL OpenML run's Pipeline (including its specific preprocessing)
    and uses the task's ``fold`` train/test split as member/non-member labels.

    Parameters
    ----------
    run_id: OpenML run ID (e.g. 3990257).
    fold: Cross-validation fold index (0-based).
    repeat: Repetition index for repeated CV (0-based).
    n_shadow_models: Number of shadow models for LiRA-style attacks.
    shadow_training_mode: Audit split style ("holdout" or "transductive").
    random_state: Standard PRNG seed
    strict_version: Whether to fail if the local scikit-learn version does not strictly
                    match the one used during the OpenML upload. Recommended: False.
    """

    # Get OpenML ids
    run = openml.runs.get_run(run_id)
    task_id = run.task_id
    task = openml.tasks.get_task(task_id)

    # Automatically reconstruct the FULL pipeline from the run!
    # By passing `strict_version=False`, it won't crash if an old run was trained
    # on an older scikit-learn version, attempting a best-effort initialization.
    model_blueprint = initialize_model_from_run(run_id, strict_version=strict_version)

    if hasattr(model_blueprint, "steps"):
        model_name = f"Pipeline({type(model_blueprint.steps[-1][1]).__name__})"
    else:
        model_name = type(model_blueprint).__name__

    logger.info(f"OpenML run {run_id}: task={task_id}, model={model_name}")

    est_params = getattr(task, "estimation_parameters", None) or {}
    n_folds = est_params.get("number_folds")
    n_repeats = est_params.get("number_repeats")
    try:
        n_folds_int = int(n_folds) if n_folds is not None else 1
        n_repeats_int = int(n_repeats) if n_repeats is not None else 1
    except (TypeError, ValueError):
        n_folds_int, n_repeats_int = 1, 1

    if n_folds_int > 1 or n_repeats_int > 1:
        logger.warning(
            f"OpenML task {task_id} uses resampling ({n_repeats_int}x{n_folds_int}-fold CV): "
            f"the run corresponds to {n_repeats_int * n_folds_int} models, not one. "
            f"Auditing a locally re-trained model on fold={fold}, repeat={repeat} with "
            f"the run's hyperparameters — this is NOT the exact model from the OpenML run."
        )

    dataset_name = f"openml_run_{run_id}_{task.get_dataset().name}"

    def _dataset_factory() -> MIADataset:
        return _build_raw_openml_mia_dataset(task_id, fold, repeat)

    return build_sklearn_use_case(
        dataset_name=dataset_name,
        model_name=model_name,
        model_blueprint=model_blueprint,
        wrapper_class=ScikitClassifierWrapper,
        dataset_factory=_dataset_factory,
        n_shadow_models=n_shadow_models,
        random_state=random_state,
        shadow_training_mode=shadow_training_mode,
    )
