# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

# pylint: disable=redefined-outer-name

import json
import logging
import logging.config
from collections.abc import Sequence
from typing import Any, cast

import numpy as np
import torch
from datasets import Dataset as ArrowDataset
from sklearn.datasets import make_regression
from sklearn.ensemble import RandomForestRegressor
from torch.utils.data import DataLoader

from paname.config import env_config
from paname.estimator.base import LossEstimator
from paname.io.dataset import MIADataset


logging.config.dictConfig(json.loads(env_config.logging_conf_str))
logger = logging.getLogger(name="scripts")


def train_target_model(X, y):  # TODO this is not a dataloader !!!
    target_model = RandomForestRegressor(max_depth=2, random_state=0)
    target_model.fit(X, y)
    return target_model


ScikitBatch = tuple[np.ndarray, np.ndarray]
BatchLoss = Sequence[float]


class ScikitLearnRegressionLossEstimator(LossEstimator):
    def __init__(self, model):
        self.model = model

    def get_loss(self, batch: ScikitBatch) -> BatchLoss:
        """Assumes a batch is consistent with an iteration yield of the associated dataloader.
        User choose what is loss."""

        x, y = batch
        y_hat = self.model.predict(x)
        return list((y - y_hat) ** 2)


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
    ones = [1] * len(dataset)
    dataset = dataset.map(lambda sample: {"membership": 1})
    dataset = MIADataset(dataset)

    # Function to build dataloader (returns X,y tuples)
    def get_dataloader(dataset: MIADataset, batch_size=32):
        def data_collate(batch: Any) -> ScikitBatch:  # TODO type the raw Arrow dataset batch ?
            x_batch = torch.stack([item["x"] for item in batch]).numpy()
            y_batch = torch.stack([item["y"] for item in batch]).numpy()
            return x_batch, y_batch

        dataset = dataset.with_format("torch")
        return DataLoader(dataset, batch_size=batch_size, collate_fn=data_collate)  # type: ignore

    # Instanciate Target Model Wrapper
    custom_wrapped_model = ScikitLearnRegressionLossEstimator(user_model)

    ########################### MODEL ACCESS  #############################

    # Loss computation only runs on LossEstimator
    def compute_loss(loss_estimator: LossEstimator, batch: Any):
        return loss_estimator.get_loss(batch)

    # Compute the get_loss
    full_batch: ScikitBatch = next(iter(get_dataloader(dataset)))
    first_batch_loss = compute_loss(custom_wrapped_model, full_batch)
    logger.info("Loss : %s", first_batch_loss)

    ########################### ORIGINAL DATA ACCESS #############################

    def generate_tabular_neighboor(sample):
        sample["x"] = list(np.array(sample["x"]) + np.random.normal())
        return sample

    dataset_neighboors = dataset.map(generate_tabular_neighboor, batched=False)
    # TODO Quick fix to ensure map yields a MIADataset
    dataset_neighboors = cast(MIADataset, dataset_neighboors)
    dataloader_neighboors = get_dataloader(dataset_neighboors)

    # Compute the get_loss on neighboors
    full_batch: ScikitBatch = next(iter(dataloader_neighboors))
    first_batch_loss = compute_loss(custom_wrapped_model, full_batch)
    logger.info("Loss : %s", first_batch_loss)

    ########################### RUN LOSS MIA #############################

    from paname.attacks.mia.loss_mia import LossMIA

    loss_mia = LossMIA(custom_wrapped_model)
    score_mia = loss_mia.compute_mia_score(dataset, lambda dataset: get_dataloader(dataset))
    logger.info("Score loss mia : %s", score_mia)
