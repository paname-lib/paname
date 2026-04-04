"""
Dataset : Iris
Target Model : Scikit-learn RandomForestClassifier
Fine-tuning : NO
"""

# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

import pickle
from pathlib import Path

import numpy as np
import pytest
from datasets import Dataset as ArrowDataset
from datasets import concatenate_datasets
from sklearn.base import clone
from sklearn.datasets import load_iris
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from paname.extraction_techniques.mia.lira import LiRA
from paname.extraction_techniques.mia.rmia import RMIA
from paname.extraction_techniques.mia.shadow_models.base import ResamplingDetails
from paname.extraction_techniques.mia.shadow_models.local_model import LocalModelShadowModelPool
from paname.io.dataset import MIADataset
from paname.signal_extraction.model_wrappers.sklearn import ScikitClassifierWrapper
from paname.use_cases.base import PanameUseCase
from paname.use_cases.sklearn_helpers import (
    build_mia_dataset_from_x_y,
    get_x_y_from_mia_dataset,
    sklearn_dataloader_builder,
)
from paname.utils.resampling import indices_to_mask, resampling_indices_strict_half


_DATASET_NAME = "synthetic-classification"
_MODEL_NAME = "GradientBoostingClassifier"
_MODEL_BLUEPRINT = GradientBoostingClassifier(n_estimators=30, max_depth=3, random_state=0)

TMP_PATH = Path("/tmp/paname_test_sklearn_lira")

N_SHADOW_MODELS = 6
RANDOM_STATE = 0
N_TRAINING = 150
N_SAMPLES = 4 * N_TRAINING
N_FEATURES = 5


### --- Dataset ---


def build_classification_mia_dataset(
    n_samples: int, n_members: int, n_features: int, n_informative: int, random_state: int
):
    """MIADataset with first half members then second half non-members."""
    from sklearn.datasets import make_classification

    X, y = make_classification(
        n_samples=n_samples,
        n_features=n_features,
        random_state=random_state,
        n_informative=n_informative,
        n_redundant=0,
        n_repeated=0,
        flip_y=0.2,
    )

    return build_mia_dataset_from_x_y(X, y, n_samples, n_members)  # type: ignore


def _build_dataset(random_state: int = RANDOM_STATE) -> MIADataset:
    return build_classification_mia_dataset(
        n_samples=N_SAMPLES,
        n_members=N_TRAINING,
        n_features=N_FEATURES,
        n_informative=N_FEATURES,
        random_state=random_state,
    )


DATASET = _build_dataset()


def _build_offline_population_and_audit(whole_dataset: MIADataset) -> tuple[MIADataset, MIADataset]:
    dataset_members = MIADataset(whole_dataset.huggingface_dataset.filter(lambda x: x["membership"] == 1))
    dataset_nonmembers = MIADataset(whole_dataset.huggingface_dataset.filter(lambda x: x["membership"] == 0))
    n_nonmembers = len(dataset_nonmembers)
    n_pop = n_nonmembers // 2
    dataset_population = MIADataset(dataset_nonmembers.huggingface_dataset.select(range(n_pop)))
    dataset_audit_nonmembers = MIADataset(dataset_nonmembers.huggingface_dataset.select(range(n_pop, n_nonmembers)))
    dataset_audit = MIADataset(
        concatenate_datasets([dataset_members.huggingface_dataset, dataset_audit_nonmembers.huggingface_dataset])
    )
    return dataset_population, dataset_audit


def _load_calibration_dataset() -> MIADataset:
    dataset_population, dataset_audit = _build_offline_population_and_audit(DATASET)
    return dataset_population


def _load_audit_dataset() -> MIADataset:
    dataset_population, dataset_audit = _build_offline_population_and_audit(DATASET)
    return dataset_audit


# Needed for the shadow model pool training
POPULATION_DATASET = _load_calibration_dataset()
AUDIT_DATASET = _load_audit_dataset()

### --- Model ---


def _build_target_model(
    mia_dataset: MIADataset, model_blueprint: GradientBoostingClassifier
) -> GradientBoostingClassifier:
    dataset_members = MIADataset(mia_dataset.huggingface_dataset.filter(lambda x: x["membership"] == 1))
    X_member, y_member = get_x_y_from_mia_dataset(dataset_members)

    target_model = clone(model_blueprint)
    target_model.fit(X_member, y_member)

    X_all, y_all = get_x_y_from_mia_dataset(mia_dataset)
    membership = np.array(mia_dataset["membership"])
    train_acc = target_model.score(X_member, y_member)
    test_acc = target_model.score(X_all[membership == 0], y_all[membership == 0])

    # TODO log it instead
    print(f"Target model trained. Train acc: {train_acc:.3f}, Test acc: {test_acc:.3f}")

    return target_model


### --- MIA Dataset & ModelWrapper ---


def _load_model_wrapper() -> ScikitClassifierWrapper:
    target_model = _build_target_model(_build_dataset(), _MODEL_BLUEPRINT)
    return ScikitClassifierWrapper(target_model)  # type: ignore


def _train_shadow_models(population_dataset: MIADataset, tmp_path: Path):
    # Train shadow models with HALF resampling on population only.
    X, y = get_x_y_from_mia_dataset(population_dataset)

    indices_list = resampling_indices_strict_half(N_SHADOW_MODELS, len(population_dataset))
    masks = [indices_to_mask(idx, len(population_dataset)) for idx in indices_list]

    model_paths: list[Path] = []
    for i, member_indices in enumerate(indices_list):
        shadow = GradientBoostingClassifier(n_estimators=30, max_depth=3, random_state=RANDOM_STATE + i + 1)
        shadow.fit(X[member_indices], y[member_indices])

        path = tmp_path / f"shadow_{i}.pkl"
        with open(path, "wb") as f:
            pickle.dump(shadow, f)
        model_paths.append(path)

    return model_paths, masks


def _load_model(path: Path):
    with open(path, "rb") as f:
        return pickle.load(f)


def _wrap_model(model) -> ScikitClassifierWrapper:
    return ScikitClassifierWrapper(model)


def _load_shadow_pool(tmp_path: Path) -> LocalModelShadowModelPool:
    model_paths, masks = _train_shadow_models(POPULATION_DATASET, tmp_path)
    return LocalModelShadowModelPool(
        resampling_details=ResamplingDetails(membership_masks=masks),
        model_paths=model_paths,
        model_loader=_load_model,
        model_wrapper=_wrap_model,
    )


def _load_shadow_pool_audit(tmp_path: Path) -> LocalModelShadowModelPool:
    model_paths, masks = _train_shadow_models(AUDIT_DATASET, tmp_path)
    return LocalModelShadowModelPool(
        resampling_details=ResamplingDetails(membership_masks=masks),
        model_paths=model_paths,
        model_loader=_load_model,
        model_wrapper=_wrap_model,
    )


SKLEARN_CLASSIFIER_SYNTHETIC = PanameUseCase(
    name=f"{_DATASET_NAME}_{_MODEL_NAME}",
    model_wrapper_factory=_load_model_wrapper,
    calibration_dataset_factory=_load_calibration_dataset,
    audit_dataset_factory=_load_audit_dataset,
    dataloader_builder=sklearn_dataloader_builder,
    target_model_name=_MODEL_NAME,
    shadow_model_pool_factory=_load_shadow_pool,
)


SKLEARN_CLASSIFIER_SYNTHETIC_TRANSDUCTIVE = PanameUseCase(
    name=f"{_DATASET_NAME}_{_MODEL_NAME}",
    model_wrapper_factory=_load_model_wrapper,
    calibration_dataset_factory=_load_audit_dataset,
    audit_dataset_factory=_load_audit_dataset,
    dataloader_builder=sklearn_dataloader_builder,
    target_model_name=_MODEL_NAME,
    shadow_model_pool_factory=_load_shadow_pool_audit,
)
