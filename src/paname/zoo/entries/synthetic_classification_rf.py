# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

"""Synthetic binary classification + RandomForestClassifier zoo entry."""

import numpy as np
from sklearn.base import BaseEstimator, clone
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier

from paname.io.dataset import MIADataset
from paname.signal_extraction.estimators.sklearn import ScikitClassifierWrapper
from paname.zoo.base import ZooEntry, ZooEntryCard
from paname.zoo.utils import (
    build_scikit_dataloader,
    get_mia_dataset_from_x_y_membership,
    get_x_y_membership_from_sklearn_mia_dataset,
)


SEED = 42
N_SAMPLES = 400
N_FEATURES = 20
N_INFORMATIVE = 3
N_REDUNDANT = 2
MEMBER_RATIO = 0.7
CLASSIFIER_MODEL_BLUEPRINT = RandomForestClassifier(max_depth=5, random_state=SEED)


# Use-case internal helpers


def _make_data_with_membership():
    X, y = make_classification(
        n_samples=N_SAMPLES,
        n_features=N_FEATURES,
        n_informative=N_INFORMATIVE,
        n_redundant=N_REDUNDANT,
        n_clusters_per_class=2,
        random_state=SEED,
    )
    rng = np.random.default_rng(SEED)
    membership = rng.binomial(1, MEMBER_RATIO, size=len(X)).astype(bool)
    return X, y, membership


def _train_model(X, y) -> BaseEstimator:
    clf: BaseEstimator = clone(CLASSIFIER_MODEL_BLUEPRINT)  # type: ignore
    clf.fit(X, y)  # type: ignore
    return clf


# Zoo entry callables


def _load_target_model():
    X, y, membership = _make_data_with_membership()
    return _train_model(X[membership], y[membership])


def _load_model_wrapper(model):
    return ScikitClassifierWrapper(model)


def _load_target_model_dataset():
    X, y, membership = _make_data_with_membership()
    X = np.array(X)
    y = np.array(y)
    return get_mia_dataset_from_x_y_membership(X, y, list(membership))


def _train_shadow(mia_dataset: MIADataset):
    X, y, _ = get_x_y_membership_from_sklearn_mia_dataset(mia_dataset)
    return _train_model(X, y)


# Full Zoo Entry

synthetic_classification_randomforest = ZooEntry(
    card=ZooEntryCard(
        name="synthetic-classification-rf",
        modality="tabular",
        task="classification",
        framework="sklearn",
        description="Synthetic binary classification (make_classification) with RandomForestClassifier",
    ),
    load_target_model=_load_target_model,
    load_model_wrapper=_load_model_wrapper,
    load_target_model_dataset=_load_target_model_dataset,
    load_population_dataset=None,
    dataloader_builder=build_scikit_dataloader,
    train_shadow_fn=_train_shadow,
)
