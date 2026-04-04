# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT


from collections.abc import Sequence

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor

from paname.extraction_techniques.mia.loss import LossMIA
from paname.io.dataset import MIADataset
from paname.metrics.metrics import calibrate_decision_threshold
from paname.signal_extraction.model_wrappers.sklearn import ScikitRegressorWrapper
from tests.functional.scikit_helpers import (
    build_regression_mia_dataset,
    sklearn_dataloader_builder,
    get_x_y_from_mia_dataset,
)


ScikitBatch = tuple[np.ndarray, np.ndarray]
BatchLoss = Sequence[float]

RANDOM_STATE = 42
N_SAMPLES = 200
N_MEMBERS = 100
N_FEATURES = 3

FPR = 0.05
TPR_MIN, TPR_MAX = 0.1, 0.2


def train_target_model(X, y):
    target_model = GradientBoostingRegressor(n_estimators=30, max_depth=4, random_state=RANDOM_STATE)
    target_model.fit(X, y)
    return target_model


# --- TESTS ---


def test_run_loss_mia():
    """Test get_loss with a full batch of real data."""

    ## Get initial state

    # TODO Should these be deported to fixtures ?

    # Build Dataset
    mia_dataset = build_regression_mia_dataset(
        n_samples=N_SAMPLES, n_members=N_MEMBERS, n_features=N_FEATURES, random_state=RANDOM_STATE
    )

    # Build Scikit-learn Model from Dataset (members)
    dataset_members = MIADataset(mia_dataset.huggingface_dataset.filter(lambda x: x["membership"]))
    X, y = get_x_y_from_mia_dataset(dataset_members)

    # Train regressor
    regressor = train_target_model(X, y)
    regressor_signal_extractor = ScikitRegressorWrapper(regressor)  # type: ignore

    ## Run the MIA
    loss_mia = LossMIA(regressor_signal_extractor)
    loss_mia.fit_mia(mia_dataset, sklearn_dataloader_builder)
    mia_scores = loss_mia.compute_mia_score(mia_dataset, sklearn_dataloader_builder)

    ## Assertions on MIA results
    assert len(mia_scores) == len(mia_dataset)
    assert np.all(np.isfinite(mia_scores))

    # threshold calibration
    membership = np.array(mia_dataset["membership"])
    mia_scores_nonmember = mia_scores[membership == 0]
    threshold = calibrate_decision_threshold(mia_scores_nonmember, fpr=FPR)
    assert np.min(mia_scores_nonmember) <= threshold <= np.max(mia_scores_nonmember)

    # Predict
    predictions = mia_scores > threshold

    # Compute metrics
    tp = np.sum(predictions & (membership == 1))
    fp = np.sum(predictions & (membership == 0))
    tpr = tp / sum(mia_dataset["membership"])
    fpr = fp / (len(mia_dataset) - sum(mia_dataset["membership"]))

    assert fpr <= FPR  # Assert consistency between prescribed FPR, and empirical fpr
    assert TPR_MIN < tpr < TPR_MAX  # Assert TPR is higher than FPR : at given FPR we perform better than random
