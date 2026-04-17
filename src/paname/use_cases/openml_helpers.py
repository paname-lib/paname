# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Generic helpers for building MIA use cases from OpenML tasks and runs.

Usage examples:
    # From a run ID — reuses the run's hyperparameters and one of the task's folds.
    # NOTE: the audited model is re-trained locally; it is NOT the exact model whose
    # predictions were uploaded to OpenML (CV runs correspond to K models, not one).
    use_case = build_openml_use_case_from_run(run_id=3990257)

    # From a task ID with a custom model:
    from sklearn.ensemble import GradientBoostingClassifier
    use_case = build_openml_task_use_case(
        task_id=7592,
        model_blueprint=GradientBoostingClassifier(n_estimators=100, max_depth=5),
        n_members=500,
        n_non_members=500,
    )
"""

import importlib
import inspect
import json
import logging
from typing import Any

import numpy as np
import openml
import openml.flows
import openml.runs
import openml.tasks
from openml.flows import OpenMLFlow
from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline as SklearnPipeline
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder

from paname.io.dataset import MIADataset
from paname.signal_extraction.model_wrappers.sklearn import ScikitClassifierWrapper
from paname.use_cases.base import PanameUseCase, ShadowTrainingMode
from paname.use_cases.sklearn_helpers import build_mia_dataset_from_x_y_membership, build_sklearn_use_case

logger = logging.getLogger("paname")


def _import_sklearn_class(class_path: str) -> type:
    """Import a sklearn class, walking up the module path on ImportError.

    Handles old sklearn module paths like ``sklearn.tree.tree.DecisionTreeClassifier``
    that were flattened in modern versions to ``sklearn.tree.DecisionTreeClassifier``.
    """
    module_name, class_name = class_path.rsplit(".", 1)
    for _ in range(4):
        try:
            return getattr(importlib.import_module(module_name), class_name)  # type: ignore[return-value]
        except (ImportError, AttributeError):
            if "." not in module_name:
                break
            module_name = module_name.rsplit(".", 1)[0]
    raise ImportError(f"Cannot import sklearn class: {class_path}")


def _parse_param_value(raw: str) -> Any:
    """Parse a JSON-encoded OpenML parameter value."""
    try:
        return json.loads(raw)
    except (json.JSONDecodeError, TypeError, ValueError):
        return raw


def _find_classifier_flow(flow: OpenMLFlow) -> OpenMLFlow:
    """Recursively descend into Pipeline/wrapper flows to find the leaf classifier.

    Follows keys ``classifier`` → ``estimator`` → ``final_estimator`` at each level,
    so it handles e.g. Pipeline(classifier=FixedThresholdClassifier(estimator=RFC)).
    """
    if not flow.components:
        return flow
    for key in ("classifier", "estimator", "final_estimator"):
        if key in flow.components:
            return _find_classifier_flow(flow.components[key])
    return _find_classifier_flow(list(flow.components.values())[-1])


def _reconstruct_estimator_from_run(run_id: int) -> BaseEstimator:
    """Reconstruct the classifier from an OpenML run.

    Handles old sklearn class paths (e.g. ``sklearn.tree.tree.DecisionTreeClassifier``)
    and skips parameters that no longer exist in the current sklearn version.
    """
    run = openml.runs.get_run(run_id)
    flow = openml.flows.get_flow(run.flow_id)
    clf_flow = _find_classifier_flow(flow)

    clf_class: type[BaseEstimator] = _import_sklearn_class(clf_flow.name)
    valid_params = set(inspect.signature(clf_class.__init__).parameters.keys()) - {"self"}

    component_id = str(clf_flow.flow_id)
    params: dict[str, Any] = {}
    for setting in run.parameter_settings or []:
        if setting["oml:component"] == component_id and setting["oml:name"] in valid_params:
            params[setting["oml:name"]] = _parse_param_value(setting["oml:value"])

    logger.info(f"Reconstructed {clf_class.__name__} from run {run_id} with params: {params}")
    try:
        return clf_class(**params)
    except (TypeError, ValueError) as e:
        logger.warning(f"Could not instantiate {clf_class.__name__} with run params ({e}); falling back to defaults.")
        return clf_class()


def _build_openml_mia_dataset(
    task_id: int,
    fold: int = 0,
    repeat: int = 0,
    # n_members: int | None = None,
    # n_non_members: int | None = None,
    # balance: bool = False,
    random_state: int = 42,
) -> MIADataset:
    """Build an MIADataset from an OpenML task using its actual train/test split.

    Training samples become members, test samples become non-members.
    Applies a standard preprocessing pipeline (numeric imputation + passthrough,
    categorical imputation + ordinal encoding) to produce numeric numpy arrays.

    Parameters
    ----------
    balance:
        If True (default), cap members at ``len(test_idx)`` so the dataset is
        balanced 1:1. This is important for LiRA/RMIA: with a 10-fold CV task
        the raw split is 9:1 (members:non-members), causing shadow models to
        train on only ~28% of what the target model trains on. Balancing brings
        the shadow/target training-size ratio to ~0.5, matching the synthetic
        use cases.
    # TODO : balance artificially reduces the number of members in the case of shadow models, so 
    we will build shadow models with way less samples, not great. Can't we juste reweight for RMIA/LiRA ? Intead of balancing data
    """

    # Download dataset
    task = openml.tasks.get_task(task_id, download_splits=True)
    dataset = task.get_dataset()
    X, y, _, _ = dataset.get_data(target=task.target_name)  # type: ignore[arg-type]

    # Preprocess TODO: shouldn't it be AFTER the split ? (to avoid data contamination ?)
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)

    cat_cols = X.select_dtypes(include=["category", "object"]).columns.tolist()
    num_cols = X.select_dtypes(include=["number"]).columns.tolist()

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="mean"), num_cols),
            (
                "cat",
                SklearnPipeline([
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("encoder", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
                ]),
                cat_cols,
            ),
        ]
    )
    X_processed = preprocessor.fit_transform(X).astype(np.float32)

    # Do Split
    train_idx, test_idx = task.get_train_test_split_indices(fold=fold, repeat=repeat)

    """ Optional : subsample
    rng = np.random.RandomState(random_state)
    if n_non_members is not None and n_non_members < len(test_idx):
        test_idx = rng.choice(test_idx, size=n_non_members, replace=False)

    # Balance: cap members at non-member count so shadow models train on
    # comparable data volume as the target model.

    effective_n_members = n_members if n_members is not None else (len(test_idx) if balance else len(train_idx))
    if effective_n_members < len(train_idx):
        train_idx = rng.choice(train_idx, size=effective_n_members, replace=False)
    """
        
    X_all = np.vstack([X_processed[train_idx], X_processed[test_idx]])
    y_all = np.hstack([y_encoded[train_idx], y_encoded[test_idx]])
    membership = [True] * len(train_idx) + [False] * len(test_idx)

    logger.info(
        f"OpenML task {task_id}: {len(train_idx)} members, {len(test_idx)} non-members"
        f" (fold={fold}, repeat={repeat})" #, balance={balance})"
    )
    return build_mia_dataset_from_x_y_membership(X_all, y_all, membership)


def build_openml_use_case_from_run(
    run_id: int,
    fold: int = 0,
    repeat: int = 0,
    # n_members: int | None = None,
    # n_non_members: int | None = None,
    # balance: bool = True,
    n_shadow_models: int = 6,
    random_state: int = 0,
    shadow_training_mode: ShadowTrainingMode = "holdout",
) -> PanameUseCase:
    """Build a MIA use case from an OpenML run ID.

    .. warning::
        An OpenML run on a cross-validated task corresponds to K models (one per
        fold), not a single deployed artifact. This helper reuses only the run's
        **hyperparameters** and **dataset**; the audited model is re-trained
        locally on ``fold``'s training split. It is NOT the exact model whose
        predictions are stored in the OpenML run. A warning is logged when the
        underlying task is CV-based so this is not silent.

    Reconstructs the run's classifier (same hyperparameters, handling old sklearn
    class paths) and uses the task's ``fold`` train/test split as member/non-member
    labels. The model is re-trained on members to match the standard MIA setup.

    Parameters
    ----------
    run_id:
        OpenML run ID (e.g. 3990257).
    fold:
        Cross-validation fold index (0-based).
    repeat:
        Repetition index for repeated CV (0-based).
    n_members:
        Cap on training samples used as members. ``None`` uses the full fold.
    n_non_members:
        Cap on test samples used as non-members. ``None`` uses the full fold.
    balance:
        Cap members at ``len(test_fold)`` so the dataset is 1:1 balanced.
        Strongly recommended for LiRA/RMIA — raw OpenML CV splits are often
        9:1 (members:non-members), causing shadow models to train on a fraction
        of the target model's data.
    n_shadow_models:
        Number of shadow models for LiRA-style attacks.
    random_state:
        Base RNG seed for shadow model training and subsampling.
    shadow_training_mode:
        ``"holdout"`` (default) splits the dataset into disjoint calibration +
        audit halves. ``"transductive"`` keeps the whole dataset as the audit
        set and resamples shadow IN/OUT from it — recommended when the
        non-member pool is small (typical for OpenML CV tasks). Not compatible
        with attack-model MIAs.
    """

    # Get OpenML ids
    run = openml.runs.get_run(run_id)
    task_id = run.task_id
    task = openml.tasks.get_task(task_id)

    # Get Model information for run
    model_blueprint = _reconstruct_estimator_from_run(run_id)
    model_name = type(model_blueprint).__name__

    logger.info(f"OpenML run {run_id}: task={task_id}, model={model_name}")

    # Get Split #TODO too much code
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

   # Dataset information 
    dataset_name = f"openml_run_{run_id}_{task.get_dataset().name}"
    def _dataset_factory() -> MIADataset:
        return _build_openml_mia_dataset(task_id, fold, repeat, random_state)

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