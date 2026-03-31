# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT


import pickle
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from sklearn.tree import DecisionTreeClassifier

from paname.extraction_techniques.mia.noise_label_only import NoiseLabelOnlyMIA
from paname.io.dataset import MIADataset
from paname.perturbator.gaussian_perturbation_estimator import (
    ScikitGaussianNoisePerturbator,
)
from paname.signal_extraction.model_wrappers.sklearn import ScikitClassifierWrapper
from tests.functional.scikit_helpers import (
    build_classification_mia_dataset,
    build_scikit_dataloader,
    get_x_y_from_mia_dataset,
)


RANDOM_STATE = 0
N_TRAINING = 300
N_POPULATION = 200  # So shadow model train on 400/2=200=N_TRAINING same as target model for maximal fidelity
N_SAMPLES = N_TRAINING + N_POPULATION
N_FEATURES = 20
N_INFORMATIVE = 15

# Strengh of perturbations
DEFAULT_STD_RATIO = 0.1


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


## Test mia


def test_noise_label_only_mia(tmp_path):

    ## Seed set globally for the perturbation based MIA.
    # NOTE: Add seed at perturbation mia building ?
    np.random.seed(RANDOM_STATE)
    torch.manual_seed(RANDOM_STATE)

    # Build Dataset
    mia_dataset = build_classification_mia_dataset(
        n_samples=N_SAMPLES,
        n_informative=N_INFORMATIVE,
        n_members=N_TRAINING,
        n_features=N_FEATURES,
        random_state=RANDOM_STATE,
    )

    dataset_pop = MIADataset(mia_dataset.huggingface_dataset.filter(lambda x: x["membership"] == 0))

    # Build Scikit-learn Model from Dataset (members)
    dataset_members = MIADataset(mia_dataset.huggingface_dataset.filter(lambda x: x["membership"] == 1))
    X_member, y_member = get_x_y_from_mia_dataset(dataset_members)

    # Train Target Dataset
    target_model = train_target_model(X_member, y_member)

    # Build the mia
    target_estimator = ScikitClassifierWrapper(target_model)  # type: ignore

    # TODO set this parameter. First proposition : 10% of dataset std ?
    perturbation_std = np.mean(np.array(mia_dataset["x"]).std(axis=0)) * DEFAULT_STD_RATIO
    perturbation_estimator = ScikitGaussianNoisePerturbator(std=perturbation_std)

    mia = NoiseLabelOnlyMIA(
        model_wrapper=target_estimator,
        perturbation_estimator=perturbation_estimator,
    )

    ## Check acc

    train_acc = target_model.score(X_member, y_member)
    X_pop, y_pop = get_x_y_from_mia_dataset(dataset_pop)
    test_acc = target_model.score(X_pop, y_pop)
    print(f"Target Model - Train Acc: {train_acc:.3f}, Test Acc: {test_acc:.3f}")
    # If Train Acc is not significantly higher than Test Acc, the test should fail/skip
    assert train_acc > test_acc + 0.05, "Model is not overfitting enough for MIA!"

    ## Run mia

    # Fit (no-op here)
    dataloader_builder = lambda dataset: build_scikit_dataloader(dataset, batch_size=32, shuffle=False, drop_last=False)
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
        f"mia has no discriminative power: mean member score ({np.mean(member_scores):.3f}) "
        f"<= mean non-member score ({np.mean(nonmember_scores):.3f})"
    )

    # AUC should be meaningfully above 0.5 (random)
    # TODO improve mia AUC ?
    auc = roc_auc_score(membership, mia_scores)
    assert auc > 0.58, f"AUC too low ({auc:.3f}), mia is not learning."
