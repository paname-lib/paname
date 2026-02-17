# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

# pylint: disable=redefined-outer-name

import pickle
from pathlib import Path

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier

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

    np.random.seed(RANDOM_STATE)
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


# --- Test ---


def test_offline_lira_mia(tmp_path):
    # Build full dataset: first N_TRAINING are members, rest are non-members
    mia_dataset = build_classification_mia_dataset(
        n_samples=N_SAMPLES,
        n_members=N_TRAINING,
        n_features=N_FEATURES,
        n_informative=N_FEATURES,
        random_state=RANDOM_STATE,
    )

    # Train target model on members only
    dataset_members = MIADataset(mia_dataset.huggingface_dataset.filter(lambda x: x["membership"] == 1))
    X_member, y_member = get_x_y_from_mia_dataset(dataset_members)
    target_model = GradientBoostingClassifier(n_estimators=30, max_depth=3, random_state=RANDOM_STATE)
    target_model.fit(X_member, y_member)

    # Verify overfitting
    X_all, y_all = get_x_y_from_mia_dataset(mia_dataset)
    membership = np.array(mia_dataset["membership"])
    train_acc = target_model.score(X_member, y_member)
    test_acc = target_model.score(X_all[membership == 0], y_all[membership == 0])
    assert train_acc > test_acc + 0.05, "Model is not overfitting enough for MIA!"

    # Train shadow models on full population
    model_paths, masks = train_shadow_models_on_population(mia_dataset, tmp_path)

    shadow_pool = LocalModelShadowModelPool(
        resampling_details=ResamplingDetails(membership_masks=masks),
        model_paths=model_paths,
        model_loader=_load_model,
        model_signal_extractor=_wrap_model,
    )

    # Build transductive online LiRA attack
    target_estimator = ScikitClassifierLogitsExtractor(target_model)
    attack = LiraMIA(estimator=target_estimator, shadow_model_pool=shadow_pool, online=True)

    dataloader_builder = lambda dataset: build_scikit_dataloader(dataset, batch_size=32, shuffle=False, drop_last=False)

    # Score (transductive: fit and score on same dataset)
    mia_scores = attack.fit_predict_mia(mia_dataset, dataloader_builder)

    # --- Assertions ---

    assert len(mia_scores) == len(mia_dataset)
    assert np.all(np.isfinite(mia_scores))

    # Members should on average score higher than non-members
    member_scores = mia_scores[membership == 1]
    nonmember_scores = mia_scores[membership == 0]
    assert np.mean(member_scores) > np.mean(nonmember_scores), (
        f"Attack has no discriminative power: mean member score ({np.mean(member_scores):.3f}) "
        f"<= mean non-member score ({np.mean(nonmember_scores):.3f})"
    )

    # AUC above random (offline is weaker than online, so lower threshold)
    from sklearn.metrics import roc_auc_score

    auc = roc_auc_score(membership, mia_scores)
    print(auc)
    assert auc > 0.6, f"AUC too low ({auc:.3f}), attack is not learning."


def test_offline_rmia(tmp_path):
    # Build full dataset: first N_TRAINING are members, rest are non-members
    mia_dataset = build_classification_mia_dataset(
        n_samples=N_SAMPLES,
        n_members=N_TRAINING,
        n_features=N_FEATURES,
        n_informative=N_FEATURES,
        random_state=RANDOM_STATE,
    )

    # Train target model on members only
    dataset_members = MIADataset(mia_dataset.huggingface_dataset.filter(lambda x: x["membership"] == 1))
    X_member, y_member = get_x_y_from_mia_dataset(dataset_members)
    target_model = GradientBoostingClassifier(n_estimators=30, max_depth=3, random_state=RANDOM_STATE)
    target_model.fit(X_member, y_member)

    # Verify overfitting
    X_all, y_all = get_x_y_from_mia_dataset(mia_dataset)
    membership = np.array(mia_dataset["membership"])
    train_acc = target_model.score(X_member, y_member)
    test_acc = target_model.score(X_all[membership == 0], y_all[membership == 0])
    assert train_acc > test_acc + 0.05, "Model is not overfitting enough for MIA!"

    # Train shadow models on POPULATION only (non-members) — standard offline setup
    dataset_pop = mia_dataset  # MIADataset(mia_dataset.huggingface_dataset.filter(lambda x: x["membership"] == 0))
    model_paths, masks = train_shadow_models_on_population(dataset_pop, tmp_path)

    shadow_pool = LocalModelShadowModelPool(
        resampling_details=ResamplingDetails(membership_masks=masks),
        model_paths=model_paths,
        model_loader=_load_model,
        model_signal_extractor=_wrap_model,
    )

    # Build transductive online RMIA attack
    target_estimator = ScikitClassifierLogitsExtractor(target_model)
    attack = RMIA(estimator=target_estimator, shadow_model_pool=shadow_pool, online=True)

    dataloader_builder = lambda dataset: build_scikit_dataloader(dataset, batch_size=32, shuffle=False, drop_last=False)

    # Score (transductive: fit and score on same dataset)
    mia_scores = attack.fit_predict_mia(mia_dataset, dataloader_builder)

    # --- Assertions ---

    assert len(mia_scores) == N_SAMPLES
    assert np.all(np.isfinite(mia_scores))

    # Members should on average score higher than non-members
    member_scores = mia_scores[membership == 1]
    nonmember_scores = mia_scores[membership == 0]
    assert np.mean(member_scores) > np.mean(nonmember_scores), (
        f"Attack has no discriminative power: mean member score ({np.mean(member_scores):.3f}) "
        f"<= mean non-member score ({np.mean(nonmember_scores):.3f})"
    )

    # AUC above random (offline is weaker than online, so lower threshold)
    from sklearn.metrics import roc_auc_score

    auc = roc_auc_score(membership, mia_scores)
    print(auc)
    assert auc > 0.7, f"AUC too low ({auc:.3f}), attack is not learning."

    ## Test Offline case

    # TODO not great there is redundancy here. Improve dataset splitting fir tests.
    mia_dataset_audit = MIADataset(mia_dataset.huggingface_dataset.select(range(N_SAMPLES - 50)))

    attack = RMIA(estimator=target_estimator, shadow_model_pool=shadow_pool, online=False)
    # Score
    attack.fit_mia(mia_dataset, dataloader_builder)
    mia_scores = attack.compute_mia_score(mia_dataset_audit, dataloader_builder)
    auc = roc_auc_score(np.array(mia_dataset_audit["membership"]), mia_scores)
    print(auc)
    assert auc > 0.7, f"AUC too low ({auc:.3f}), attack is not learning."


def test_online_rmia_subsampled_z_keeps_output_size(tmp_path):
    mia_dataset = build_classification_mia_dataset(
        n_samples=N_SAMPLES,
        n_members=N_TRAINING,
        n_features=N_FEATURES,
        n_informative=N_FEATURES,
        random_state=RANDOM_STATE,
    )

    dataset_members = MIADataset(mia_dataset.huggingface_dataset.filter(lambda x: x["membership"] == 1))
    X_member, y_member = get_x_y_from_mia_dataset(dataset_members)
    target_model = GradientBoostingClassifier(n_estimators=30, max_depth=3, random_state=RANDOM_STATE)
    target_model.fit(X_member, y_member)

    model_paths, masks = train_shadow_models_on_population(mia_dataset, tmp_path)
    shadow_pool = LocalModelShadowModelPool(
        resampling_details=ResamplingDetails(membership_masks=masks),
        model_paths=model_paths,
        model_loader=_load_model,
        model_signal_extractor=_wrap_model,
    )

    target_estimator = ScikitClassifierLogitsExtractor(target_model)
    attack = RMIA(
        estimator=target_estimator,
        shadow_model_pool=shadow_pool,
        online=True,
        z_sample_fraction=0.25,
    )
    dataloader_builder = lambda dataset: build_scikit_dataloader(dataset, batch_size=32, shuffle=False, drop_last=False)

    mia_scores = attack.fit_predict_mia(mia_dataset, dataloader_builder)

    assert len(attack.ratio_z) < len(mia_dataset)
    assert len(mia_scores) == len(mia_dataset)
