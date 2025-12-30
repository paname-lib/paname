# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT


from collections.abc import Sequence
from typing import Any

import numpy as np
import pytest
import torch
from datasets import Dataset
from sklearn.ensemble import RandomForestRegressor
from torch.utils.data import DataLoader

from paname.estimator.base import LossEstimator
from paname.io.dataset import MIADataset


ScikitBatch = tuple[np.ndarray, np.ndarray]
BatchLoss = Sequence[float]


# TODO already in scripts
def train_target_model(X, y):  # TODO this is not a dataloader !!!
    target_model = RandomForestRegressor(max_depth=2, random_state=0)
    target_model.fit(X, y)
    return target_model


# TODO Already in scripts
ScikitBatchT = tuple[np.ndarray, np.ndarray]
ScikitBatchLossT = Sequence[float]


# TODO already in scripts
class ScikitLearnRegressor(LossEstimator):
    def __init__(self, model):
        self.model = model

    def get_loss(self, batch: ScikitBatchT) -> ScikitBatchLossT:
        """Assumes a batch is consistent with an iteration yield of the associated dataloader.
        User choose what is loss."""

        x, y = batch
        y_hat = self.model.predict(x)
        return list((y - y_hat) ** 2)


@pytest.fixture(name="synthetic_data")
def fixture_synthetic_data():
    """Generates simple X, y data for regression."""
    X = np.array([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]])
    y = np.array([10.0, 20.0, 30.0])
    return X, y


@pytest.fixture(name="rf_model")
def fixture_rf_model(synthetic_data):
    """Returns a trained Random Forest model."""
    X, y = synthetic_data
    return train_target_model(X, y)


@pytest.fixture(name="regressor")
def fixture_regressor(rf_model):
    """Returns the Paname wrapper instance."""
    return ScikitLearnRegressor(rf_model)


@pytest.fixture(name="get_dataloader")
def fixture_get_dataloader():
    """Returns the Paname wrapper instance."""

    # Function to build dataloader (returns X,y tuples)
    def get_dataloader(dataset: MIADataset, batch_size=32):
        def data_collate(batch: Any) -> ScikitBatch:  # TODO type the raw Arrow dataset batch ?
            x_batch = torch.stack([item["x"] for item in batch]).numpy()
            y_batch = torch.stack([item["y"] for item in batch]).numpy()
            return x_batch, y_batch

        arrow_dataset = dataset.huggingface_dataset
        arrow_dataset = arrow_dataset.with_format("torch")
        return DataLoader(arrow_dataset, batch_size=batch_size, collate_fn=data_collate)  # type: ignore

    return get_dataloader


# --- TESTS ---


def test_get_loss_batch_consistency(regressor, synthetic_data, get_dataloader):
    """Test get_loss with a full batch of real data."""

    X, y = synthetic_data

    # Use MIADataset
    from datasets import Dataset as ArrowDataset

    dataset = ArrowDataset.from_dict({"x": X, "y": y})
    # Add the membership information and build the MIADataset
    dataset = dataset.map(lambda sample: {"membership": 1})
    dataset = MIADataset(dataset)

    # Build dataloader & get first batch
    dataloader = get_dataloader(dataset)
    batch = next(iter(dataloader))

    # Compute loss
    batch_loss = regressor.get_loss(batch)

    # Expect one loss value per sample
    assert len(batch_loss) == len(y)
    # Loss should be non-negative
    assert all(loss >= 0.0 for loss in batch_loss)
    # Assert loss values
    assert pytest.approx(np.sum(np.array(batch_loss) - np.array([16, 3.60999, 14.440000])) ** 2, abs=1e-3) == 0


def test_run_loss_mia(regressor, synthetic_data, get_dataloader):
    """Test get_loss with a full batch of real data."""

    # Build dataset
    X, y = synthetic_data
    dataset = Dataset.from_dict({"x": X, "y": y})

    # Add the membership information and build the MIADataset
    dataset = dataset.map(lambda sample: {"membership": 1})
    dataset = MIADataset(dataset)

    from paname.attacks.mia.loss_mia import LossMIA

    loss_mia = LossMIA(regressor)
    score_mia = loss_mia.compute_mia_score_from_dataset(dataset, get_dataloader)

    assert pytest.approx(np.sum(score_mia), abs=0.1) == 34.05
