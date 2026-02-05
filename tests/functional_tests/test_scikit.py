# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT


from collections.abc import Sequence
from typing import Any

import numpy as np
import pytest
import torch
from datasets import Dataset, concatenate_datasets
from sklearn.ensemble import RandomForestRegressor
from torch.utils.data import DataLoader

from paname.io.dataset import MIADataset
from paname.metrics.metrics import calibrate_decision_threshold
from paname.signal_extractor.base import LossEstimator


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
        return (y - y_hat) ** 2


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


def test_get_loss_batch_consistency(regressor, synthetic_data_member, get_dataloader):
    """Test get_loss with a full batch of real data."""

    X, y = synthetic_data_member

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


def test_run_loss_mia_audit(regressor, synthetic_data_member, synthetic_data_nonmember, get_dataloader):
    """Test get_loss with a full batch of real data."""

    # Build member dataset
    X, y = synthetic_data_member
    ds_member = Dataset.from_dict({"x": X, "y": y})
    ds_member = ds_member.map(lambda sample: {"membership": 1})
    # Build non-member dataset
    X, y = synthetic_data_nonmember
    ds_nonmember = Dataset.from_dict({"x": X, "y": y})
    ds_nonmember = ds_nonmember.map(lambda sample: {"membership": 0})

    #  Concat & Build the MIADataset
    dataset = concatenate_datasets([ds_member, ds_nonmember])
    dataset = MIADataset(dataset)

    from paname.attacks.mia.loss_mia import LossMIA

    loss_mia = LossMIA(regressor)
    mia_scores = loss_mia.compute_mia_score(dataset, get_dataloader)

    assert pytest.approx(np.sum(mia_scores), abs=0.1) == -152.54

    # threshold calibration
    membership = np.array(dataset["membership"])
    mia_scores_nonmember = mia_scores[membership == 0]
    threshold = calibrate_decision_threshold(mia_scores_nonmember, fpr=0.01)

    assert pytest.approx(threshold, abs=0.1) == -14.44

    # Predict
    predictions = mia_scores > threshold

    assert all(predictions == np.array([False, True, False, False, False, False]))

    # Compute metrics
    tp = np.sum(predictions & (membership == 1))
    fp = np.sum(predictions & (membership == 0))
    tpr = tp / len(ds_member)
    fpr = fp / len(ds_nonmember)

    assert fpr < 0.01
    assert pytest.approx(tpr) == 1 / 3
