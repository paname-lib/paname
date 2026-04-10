# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense


from collections.abc import Sequence

import numpy as np
import pytest
from datasets import Dataset as ArrowDataset
from sklearn.base import BaseEstimator
from sklearn.ensemble import RandomForestRegressor

from paname.io.dataset import MIADataset
from paname.signal_extraction.model_wrappers.sklearn import ScikitRegressorWrapper
from paname.use_cases.sklearn_helpers import sklearn_dataloader_builder


ScikitBatch = tuple[np.ndarray, np.ndarray]
BatchLoss = Sequence[float]


def train_target_model(X: np.ndarray, y: np.ndarray) -> BaseEstimator:
    target_model = RandomForestRegressor(max_depth=2, random_state=0)
    target_model.fit(X, y)
    return target_model


@pytest.fixture(name="synthetic_data_member")
def fixture_synthetic_data_member():
    """Generates simple X, y data for regression."""
    X = np.array([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]])
    y = np.array([10.0, 20.0, 30.0])
    return X, y


@pytest.fixture(name="synthetic_data_nonmember")
def fixture_synthetic_data_nonmember():
    """Generates simple X, y data for regression."""
    X = 1 + np.array([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]])
    y = np.array([10.0, 20.0, 30.0])
    return X, y


@pytest.fixture(name="rf_model")
def fixture_rf_model(synthetic_data_member):
    """Returns a trained Random Forest model."""
    X, y = synthetic_data_member
    return train_target_model(X, y)


@pytest.fixture(name="regressor")
def fixture_regressor(rf_model):
    """Returns the Paname wrapper instance."""
    return ScikitRegressorWrapper(rf_model)


# --- TESTS ---


def test_get_loss(regressor: ScikitRegressorWrapper, synthetic_data_member: tuple[np.ndarray, np.ndarray]):
    """Test get_loss with a full batch of real data."""

    X, y = synthetic_data_member

    # Use MIADataset
    dataset = ArrowDataset.from_dict({"x": X, "y": y})
    # Add the membership information and build the MIADataset
    dataset = dataset.map(lambda sample: {"membership": 1})
    dataset = MIADataset(dataset)

    # Build dataloader & get first batch
    dataloader = sklearn_dataloader_builder(dataset)
    batch = next(iter(dataloader))

    # Compute loss
    batch_loss = regressor.get_loss(batch)

    # Expect one loss value per sample
    assert len(batch_loss) == len(y)
    # Loss should be non-negative
    assert all(loss >= 0.0 for loss in batch_loss)
    # Assert loss values are consistent with the wrapped model predictions
    x_batch, y_batch = batch
    expected_loss = (y_batch - regressor.model.predict(x_batch)) ** 2
    assert np.allclose(batch_loss, expected_loss)
