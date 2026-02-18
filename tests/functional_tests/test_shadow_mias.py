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

from paname.attacks.mia.lira_mia import LiraMIA
from paname.attacks.mia.rmia import RMIA
from paname.attacks.mia.utils.abstract_shadow_model_pool import ResamplingDetails
from paname.attacks.mia.utils.local_model_shadow_model_pool import LocalModelShadowModelPool
from paname.io.dataset import MIADataset
from paname.signal_extractor.base import LabelEstimator, LogitsEstimator
from paname.utils import indices_to_mask, resampling_indices_strict_half
from tests.functional_tests.scikit_helpers import (
    ScikitBatch,
    build_classification_mia_dataset,
    build_scikit_dataloader,
    get_x_y_from_mia_dataset,
)


N_SHADOW_MODELS = 6
RANDOM_STATE = 0
N_TRAINING = 150
N_SAMPLES = 4 * N_TRAINING
N_FEATURES = 5


# --- Helpers ---


class ScikitClassifierLogitsExtractor(
    LogitsEstimator[ScikitBatch, np.ndarray],
    LabelEstimator[ScikitBatch, np.ndarray],
):
    """Wraps a scikit-learn classifier to expose log-probabilities as logits."""

    def __init__(self, model):
        self.model = model

    def get_logits(self, batch: ScikitBatch) -> np.ndarray:
        x, _ = batch
        proba = self.model.predict_proba(x)
        return np.log(proba + 1e-12)

    def get_labels(self, batch: ScikitBatch) -> np.ndarray:
        _, y = batch
        return y


def train_shadow_models_on_population(population_dataset: MIADataset, tmp_path: Path):
    """Train shadow models with HALF resampling on population only (non-members)."""
    X, y = get_x_y_from_mia_dataset(population_dataset)

    # np.random.seed(RANDOM_STATE)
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


def _build_shadow_pool(population_dataset: MIADataset, tmp_path: Path) -> LocalModelShadowModelPool:
    model_paths, masks = train_shadow_models_on_population(population_dataset, tmp_path)
    return LocalModelShadowModelPool(
        resampling_details=ResamplingDetails(membership_masks=masks),
        model_paths=model_paths,
        model_loader=_load_model,
        model_signal_extractor=_wrap_model,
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


@pytest.mark.parametrize("attack_cls,min_auc", [(LiraMIA, 0.6), (RMIA, 0.7)])
@pytest.mark.parametrize("online", [False, True])
def test_mia_fitpredict(tmp_path, dataloader_builder, attack_cls, min_auc, online):
    mia_dataset = _build_dataset()
    target_model, membership = _build_target_model_and_membership(mia_dataset)
    shadow_pool = _build_shadow_pool(mia_dataset, tmp_path)

    attack = attack_cls(
        estimator=ScikitClassifierLogitsExtractor(target_model),
        shadow_model_pool=shadow_pool,
        online=online,
    )
    mia_scores = attack.fit_predict_mia(mia_dataset, dataloader_builder)
    _assert_score_quality(mia_scores, membership, min_auc=min_auc)


@pytest.mark.parametrize("attack_cls,min_auc", [(LiraMIA, 0.65), (RMIA, 0.7)])
def test_mia_offline_fit_then_predict(tmp_path, dataloader_builder, attack_cls, min_auc):
    whole_dataset = _build_dataset()
    target_model, _ = _build_target_model_and_membership(whole_dataset)
    dataset_population, dataset_audit = _build_offline_population_and_audit(whole_dataset)
    shadow_pool = _build_shadow_pool(dataset_population, tmp_path)

    attack = attack_cls(
        estimator=ScikitClassifierLogitsExtractor(target_model),
        shadow_model_pool=shadow_pool,
        online=False,
    )
    attack.fit_mia(dataset_population, dataloader_builder)
    mia_scores = attack.compute_mia_score(dataset_audit, dataloader_builder)

    membership = np.array(dataset_audit["membership"])
    _assert_score_quality(mia_scores, membership, min_auc=min_auc)
