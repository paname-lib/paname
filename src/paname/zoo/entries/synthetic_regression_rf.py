# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

"""Synthetic regression + RandomForestRegressor zoo entry."""

import numpy as np
from sklearn.base import BaseEstimator, clone
from sklearn.datasets import make_regression
from sklearn.ensemble import RandomForestRegressor

from paname.io.dataset import MIADataset
from paname.signal_extraction.estimators.sklearn import ScikitRegressorWrapper
from paname.zoo.base import ZooEntry, ZooEntryCard
from paname.zoo.utils import (
    build_scikit_dataloader,
    get_mia_dataset_from_x_y_membership,
    get_x_y_membership_from_sklearn_mia_dataset,
)


SEED = 42
N_SAMPLES = 400
N_FEATURES = 10
MEMBER_RATIO = 0.7
REGRESSOR_MODEL_BLUEPRINT = RandomForestRegressor(max_depth=5, random_state=SEED)


# --- Internal helpers ---


def _make_data():
    X, y = make_regression(
        n_samples=N_SAMPLES,
        n_features=N_FEATURES,
        noise=0,
        random_state=SEED,
    )
    return X, y


def _train_model(X, y) -> BaseEstimator:
    reg = clone(REGRESSOR_MODEL_BLUEPRINT)
    reg.fit(X, y)
    return reg


# --- Zoo entry callables ---


def _load_target_model():
    X, y = _make_data()
    rng = np.random.RandomState(SEED)
    membership = rng.binomial(1, MEMBER_RATIO, size=len(X)).astype(bool)
    X_train, y_train = X[membership], y[membership]
    return _train_model(X_train, y_train)


def _load_model_wrapper(model):
    return ScikitRegressorWrapper(model)


def _load_target_model_dataset():
    X, y = _make_data()
    rng = np.random.RandomState(SEED)
    membership = list(rng.binomial(1, MEMBER_RATIO, size=len(X)).astype(bool))
    return get_mia_dataset_from_x_y_membership(X, y, membership)


def _train_shadow(mia_dataset: MIADataset):
    X, y, _ = get_x_y_membership_from_sklearn_mia_dataset(mia_dataset)
    return _train_model(X, y)


# --- Entry ---

synthetic_regression_randomforest = ZooEntry(
    card=ZooEntryCard(
        name="synthetic-regression-rf",
        modality="tabular",
        task="regression",
        framework="sklearn",
        description="Synthetic regression (make_regression) with RandomForestRegressor",
    ),
    _load_target_model=_load_target_model,
    _load_model_wrapper=_load_model_wrapper,
    _load_target_model_dataset=_load_target_model_dataset,
    _load_population_dataset=None,
    _dataloader_builder=build_scikit_dataloader,
    _load_train_shadow=_train_shadow,
)
