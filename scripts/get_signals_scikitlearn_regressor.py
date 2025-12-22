# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

# pylint: disable=redefined-outer-name

import json
import logging
import logging.config
from collections.abc import Sequence
from typing import Any

import numpy as np
from datasets import Dataset as ArrowDataset
from sklearn.datasets import make_regression
from sklearn.ensemble import RandomForestRegressor
from torch.utils.data import DataLoader

from paname.config import env_config
from paname.estimator.base import BaseEstimator, LossEstimator
from paname.io.dataset import MIADataset


logging.config.dictConfig(json.loads(env_config.logging_conf_str))
logger = logging.getLogger(name="scripts")


def train_target_model(X, y):  # TODO this is not a dataloader !!!
    target_model = RandomForestRegressor(max_depth=2, random_state=0)
    target_model.fit(X, y)
    return target_model


ScikitBatch = tuple[np.ndarray, np.ndarray]
BatchLoss = Sequence[float]


class ScikitLearnRegressionEstimator(LossEstimator, BaseEstimator):
    def __init__(self, model):
        self.model = model

    def get_loss(self, batch: ScikitBatch) -> BatchLoss:
        """Assumes a batch is consistent with an iteration yield of the associated dataloader.
        User choose what is loss."""

        x, y = batch
        y_hat = self.model.predict(x)
        return list((y - y_hat) ** 2)

    def get_prediction(self, batch: ScikitBatch) -> np.ndarray:
        # Assumes a batch is consistent with an iteration yield of the associated dataloader.

        x, _ = batch
        y_hat = self.model.predict(x)
        return y_hat


if __name__ == "__main__":

    ########################### USER USE-CASE #############################

    # Full data distribution
    regression = make_regression(random_state=42)  # type: ignore
    X_train: np.ndarray = regression[0]  # type: ignore
    y_train: np.ndarray = regression[1]  # type: ignore

    # Model
    user_model = train_target_model(X_train, y_train)

    ########################### USER DEFINED : Paname Adapters #############################

    # Arrow Dataset Tabular
    dataset = ArrowDataset.from_dict({"x": X_train, "y": y_train})
    # Add the membership information and build the MIADataset
    dataset = dataset.map(lambda sample: {"membership": 1})
    dataset = MIADataset(dataset)

    # Function to build dataloader (returns X,y tuples)
    def get_dataloader(dataset: MIADataset, batch_size=32):
        def data_collate(batch: Any) -> ScikitBatch:  # TODO type the raw Arrow dataset batch ?
            x_batch = np.stack([item["x"] for item in batch])
            y_batch = np.stack([item["y"] for item in batch])
            return x_batch, y_batch

        arrow_dataset = dataset.huggingface_dataset
        arrow_dataset = arrow_dataset.with_format("numpy")
        return DataLoader(arrow_dataset, batch_size=batch_size, collate_fn=data_collate)  # type: ignore

    # Instanciate Target Model Wrapper
    custom_wrapped_model = ScikitLearnRegressionEstimator(user_model)

    ########################### MODEL ACCESS  #############################

    # Loss computation only runs on LossEstimator
    def compute_loss(loss_estimator: LossEstimator, batch: Any):
        return loss_estimator.get_loss(batch)

    # Compute the get_loss
    full_batch: ScikitBatch = next(iter(get_dataloader(dataset)))
    first_batch_loss = compute_loss(custom_wrapped_model, full_batch)
    logger.info("Loss : %s", first_batch_loss)

    # Prediction computation
    def compute_prediction(pred_estimator: BaseEstimator, batch: Any):
        return pred_estimator.get_prediction(batch)

    # Compute the get_prediction
    x_batch: ScikitBatch = X_train, y_train
    full_batch_prediction = compute_prediction(custom_wrapped_model, full_batch)
    logger.info(f"Predictions : {full_batch_prediction}")

    ########################### ORIGINAL DATA ACCESS #############################

    def generate_tabular_neighbor(sample):
        sample["x"] = list(np.array(sample["x"]) + np.random.normal())
        return sample

    dataset_neighbors = MIADataset(dataset.huggingface_dataset.map(generate_tabular_neighbor, batched=False))
    dataloader_neighbors = get_dataloader(dataset_neighbors)

    # Compute the get_loss on neighbors
    full_batch: ScikitBatch = next(iter(dataloader_neighbors))
    first_batch_loss = compute_loss(custom_wrapped_model, full_batch)
    logger.info("Loss : %s", first_batch_loss)
