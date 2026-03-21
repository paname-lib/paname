# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

# pylint: disable=redefined-outer-name

import pickle
from pathlib import Path

import numpy as np
import pytest
from datasets import concatenate_datasets
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score

from paname.extraction_techniques.mia.lira import LiRA
from paname.extraction_techniques.mia.shadow_models.base import ResamplingDetails
from paname.extraction_techniques.mia.shadow_models.local_model import LocalModelShadowModelPool
from paname.io.dataset import MIADataset
from paname.signal_extraction.model_wrappers.base import LogitsAndTrueLabelModelWrapper
from paname.utils.resampling import indices_to_mask, resampling_indices_strict_half
from tests.functional.scikit_helpers import (
    ScikitBatch,
    build_classification_mia_dataset,
    build_scikit_dataloader,
    get_x_y_from_mia_dataset,
)


EPSILON = 1e-12
N_SHADOW_MODELS = 6
RANDOM_STATE = 0
N_TRAINING = 150
N_SAMPLES = 4 * N_TRAINING
N_FEATURES = 5


# --- Helpers ---


class ScikitClassifierLogitsExtractor(
    LogitsAndTrueLabelModelWrapper[ScikitBatch, np.ndarray],
):
    """Wraps a scikit-learn classifier to expose log-probabilities as logits and extract labels."""

    def __init__(self, model):
        self.model = model

    def get_logits(self, batch: ScikitBatch) -> np.ndarray:
        x, _ = batch
        proba = self.model.predict_proba(x)
        return np.log(proba + EPSILON)

    def get_true_labels(self, batch: ScikitBatch) -> np.ndarray:
        _, y = batch
        return y


def _load_model(path: Path):
    with open(path, "rb") as f:
        return pickle.load(f)


def _wrap_model(model) -> ScikitClassifierLogitsExtractor:
    return ScikitClassifierLogitsExtractor(model)


def _build_dataset(random_state: int = RANDOM_STATE) -> MIADataset:
    return build_classification_mia_dataset(
        n_samples=N_SAMPLES,
        n_members=N_TRAINING,
        n_features=N_FEATURES,
        n_informative=N_FEATURES,
        random_state=random_state,
    )


def _build_target_model_and_membership(mia_dataset: MIADataset) -> tuple[GradientBoostingClassifier, np.ndarray]:
    dataset_members = MIADataset(mia_dataset.huggingface_dataset.filter(lambda x: x["membership"] == 1))
    X_member, y_member = get_x_y_from_mia_dataset(dataset_members)

    target_model = GradientBoostingClassifier(n_estimators=30, max_depth=3, random_state=RANDOM_STATE)
    target_model.fit(X_member, y_member)

    X_all, y_all = get_x_y_from_mia_dataset(mia_dataset)
    membership = np.array(mia_dataset["membership"])
    train_acc = target_model.score(X_member, y_member)
    test_acc = target_model.score(X_all[membership == 0], y_all[membership == 0])
    assert train_acc > test_acc + 0.05, "Model is not overfitting enough for MIA!"

    return target_model, membership


def _train_shadow_models(population_dataset: MIADataset, tmp_path: Path):
    """Train shadow models with HALF resampling on population only."""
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


def _build_shadow_pool(population_dataset: MIADataset, tmp_path: Path) -> LocalModelShadowModelPool:
    model_paths, masks = _train_shadow_models(population_dataset, tmp_path)
    return LocalModelShadowModelPool(
        resampling_details=ResamplingDetails(membership_masks=masks),
        model_paths=model_paths,
        model_loader=_load_model,
        model_wrapper=_wrap_model,
    )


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


def _assert_score_quality(mia_scores: np.ndarray, membership: np.ndarray, min_auc: float) -> None:
    assert len(mia_scores) == len(membership)
    assert np.all(np.isfinite(mia_scores))
    assert np.std(mia_scores) > 0

    member_scores = mia_scores[membership == 1]
    nonmember_scores = mia_scores[membership == 0]
    assert np.mean(member_scores) > np.mean(nonmember_scores), (
        f"Attack has no discriminative power: mean member score ({np.mean(member_scores):.3f}) "
        f"<= mean non-member score ({np.mean(nonmember_scores):.3f})"
    )

    auc = roc_auc_score(membership, mia_scores)
    assert auc >= min_auc, f"AUC too low ({auc:.3f}), attack is not learning."


@pytest.fixture
def dataloader_builder():
    return lambda dataset: build_scikit_dataloader(dataset, batch_size=32, shuffle=False, drop_last=False)


# --- Tests ---


@pytest.mark.parametrize("online", [False, True])
def test_lira_fitpredict(tmp_path, dataloader_builder, online):
    mia_dataset = _build_dataset()
    target_model, membership = _build_target_model_and_membership(mia_dataset)
    shadow_pool = _build_shadow_pool(mia_dataset, tmp_path)

    attack = LiRA(
        estimator=ScikitClassifierLogitsExtractor(target_model),
        shadow_model_pool=shadow_pool,
        online=online,
    )
    mia_scores = attack.fit_compute_mia_score(mia_dataset, dataloader_builder)
    _assert_score_quality(mia_scores, membership, min_auc=0.6)


def test_lira_offline_fit_then_predict(tmp_path, dataloader_builder):
    whole_dataset = _build_dataset()
    target_model, _ = _build_target_model_and_membership(whole_dataset)
    dataset_population, dataset_audit = _build_offline_population_and_audit(whole_dataset)
    shadow_pool = _build_shadow_pool(dataset_population, tmp_path)

    attack = LiRA(
        estimator=ScikitClassifierLogitsExtractor(target_model),
        shadow_model_pool=shadow_pool,
        online=False,
    )
    attack.fit_mia(dataset_population, dataloader_builder)
    mia_scores = attack.compute_mia_score(dataset_audit, dataloader_builder)

    membership = np.array(dataset_audit["membership"])
    _assert_score_quality(mia_scores, membership, min_auc=0.65)
