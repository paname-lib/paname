# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT


import pickle
from pathlib import Path

import numpy as np
import pytest
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.exceptions import NotFittedError
from sklearn.tree import DecisionTreeClassifier

from paname.extraction_techniques.mia.shadow_models.base import ResamplingDetails
from paname.extraction_techniques.mia.shadow_models.local_model import LocalModelShadowModelPool
from paname.extraction_techniques.mia.shokri2017 import ShadowAttackModelMIA
from paname.io.dataset import MIADataset
from paname.signal_extraction.estimators.sklearn import ScikitClassifierWrapper
from paname.signal_extraction.extractors import LossExtractor
from paname.utils.resampling import indices_to_mask, resampling_indices_strict_half
from tests.functional.scikit_helpers import (
    build_classification_mia_dataset,
    build_scikit_dataloader,
    get_x_y_from_mia_dataset,
)


N_SHADOW_MODELS = 6
RANDOM_STATE = 0
N_TRAINING = 100
N_POPULATION = 200  # So shadow model train on 400/2=200=N_TRAINING same as target model for maximal fidelity
N_SAMPLES = N_TRAINING + N_POPULATION
N_FEATURES = 5


## Shadow Specific helpers


def train_shadow_models(population_dataset: MIADataset, tmp_path):
    """Train shadow models with HALF resampling, save to disk, return paths and masks.

    Trains from population dataset, which is same distribution than target model training dataset, but has no members.
    """

    X, y = get_x_y_from_mia_dataset(population_dataset)

    np.random.seed(RANDOM_STATE)
    indices_list = resampling_indices_strict_half(N_SHADOW_MODELS, N_POPULATION)
    masks = [indices_to_mask(idx, N_POPULATION) for idx in indices_list]

    model_paths: list[Path] = []
    for i, member_indices in enumerate(indices_list):
        X_train = X[member_indices]
        y_train = y[member_indices]
        shadow = GradientBoostingClassifier(n_estimators=30, max_depth=3, random_state=RANDOM_STATE + i)
        shadow.fit(X_train, y_train)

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


## Target Model Training Loop


def train_target_model(X, y):
    target_model = DecisionTreeClassifier(random_state=RANDOM_STATE)
    target_model.fit(X, y)
    return target_model


@pytest.fixture
def build_mia_context(tmp_path):
    # Build Dataset
    mia_dataset = build_classification_mia_dataset(
        n_samples=N_SAMPLES,
        n_members=N_TRAINING,
        n_features=N_FEATURES,
        n_informative=N_FEATURES,
        random_state=RANDOM_STATE,
    )

    # Build Scikit-learn Model from Dataset (members)
    dataset_members = MIADataset(mia_dataset.huggingface_dataset.filter(lambda x: x["membership"] == 1))
    X_member, y_member = get_x_y_from_mia_dataset(dataset_members)

    # Train Target Dataset
    target_model = train_target_model(X_member, y_member)

    # Build Shadow Models from population dataset
    dataset_pop = MIADataset(mia_dataset.huggingface_dataset.filter(lambda x: x["membership"] == 0))

    # Train Shadow Models
    model_paths, masks = train_shadow_models(dataset_pop, tmp_path)

    # Build shadow model pool
    resampling_details = ResamplingDetails(membership_masks=masks)
    shadow_pool = LocalModelShadowModelPool(
        resampling_details=resampling_details,
        model_paths=model_paths,
        model_loader=_load_model,
        model_wrapper=_wrap_model,
    )

    # Build the wrapper
    target_estimator = ScikitClassifierWrapper(target_model)  # type: ignore

    return mia_dataset, dataset_pop, dataset_members, target_estimator, shadow_pool


def dataloader_builder(dataset):
    return build_scikit_dataloader(dataset, batch_size=32, shuffle=False, drop_last=False)


## Test MIA


def test_compute_mia_score_without_fit_raises(build_mia_context):
    mia_dataset, _, _, target_estimator, shadow_pool = build_mia_context

    loss_signal = LossExtractor()

    mia = ShadowAttackModelMIA(
        estimator=target_estimator,
        shadow_model_pool=shadow_pool,
        signal_extractor=loss_signal,
    )

    with pytest.raises(NotFittedError, match="must be fitted"):
        # Score (without fit first, should fail)
        mia.compute_mia_score(mia_dataset, dataloader_builder)


def test_shadow_attack_model_mia(build_mia_context):
    mia_dataset, dataset_pop, dataset_members, target_estimator, shadow_pool = build_mia_context

    loss_extractor = LossExtractor()
    mia = ShadowAttackModelMIA(
        estimator=target_estimator,
        shadow_model_pool=shadow_pool,
        signal_extractor=loss_extractor,
    )

    ## Check acc

    X_member, y_member = get_x_y_from_mia_dataset(dataset_members)
    train_acc = target_estimator.model.score(X_member, y_member)
    X_pop, y_pop = get_x_y_from_mia_dataset(dataset_pop)
    test_acc = target_estimator.model.score(X_pop, y_pop)
    print(f"Target Model - Train Acc: {train_acc:.3f}, Test Acc: {test_acc:.3f}")
    # If Train Acc is not significantly higher than Test Acc, the test should fail/skip
    assert train_acc > test_acc + 0.05, "Model is not overfitting enough for MIA!"

    ## Run MIA

    # Fit (trains the binary classifier on shadow signals)
    mia.fit_mia(dataset_pop, dataloader_builder)

    # Score
    mia_scores = mia.compute_mia_score(mia_dataset, dataloader_builder)

    # --- Assertions ---

    # Scores should be one per sample
    assert len(mia_scores) == N_SAMPLES

    # Scores should be probabilities in [0, 1]
    assert np.all(mia_scores >= 0.0)
    assert np.all(mia_scores <= 1.0)

    # Membership
    membership = np.array(mia_dataset.huggingface_dataset.with_format("numpy")["membership"])

    # Members should on average score higher than non-members
    member_scores = mia_scores[membership == 1]
    nonmember_scores = mia_scores[membership == 0]
    assert np.mean(member_scores) > np.mean(nonmember_scores), (
        f"MIA has no discriminative power: mean member score ({np.mean(member_scores):.3f}) "
        f"<= mean non-member score ({np.mean(nonmember_scores):.3f})"
    )

    # AUC should be meaningfully above 0.5 (random)
    from sklearn.metrics import roc_auc_score

    auc = roc_auc_score(membership, mia_scores)
    assert auc > 0.65, f"AUC too low ({auc:.3f}), MIA is not learning."
