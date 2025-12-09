# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

import json
import logging
import logging.config
from typing import Any, Sequence, Tuple

import numpy as np
import torch
from datasets import Dataset as ArrowDataset
from sklearn.datasets import make_regression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
from torch.utils.data import DataLoader

from paname.config import env_config
from paname.estimator.base import LossEstimator


logging.config.dictConfig(json.loads(env_config.logging_conf_str))
logger = logging.getLogger(name="scripts")


def train_target_model(X, y):  # TODO this is not a dataloader !!!
    target_model = RandomForestRegressor(max_depth=2, random_state=0)
    target_model.fit(X, y)
    return target_model


ScikitBatchT = Tuple[np.ndarray, np.ndarray]
ScikitBatchLossT = Sequence[float]


class ScikitLearnRegressor(LossEstimator):
    def __init__(self, model):
        self.metric = mean_squared_error  # TODO user-defined ?
        self.model = model

    def get_loss(self, batch: ScikitBatchT) -> ScikitBatchLossT:
        """Assumes a batch is consistent with an iteration yield of the associated dataloader.
        User choose what is loss."""

        x, y = batch

        y_hat = self.model.predict(x)
        return list(
            np.array([self.metric([y_i], [y_hat_i]) for y_i, y_hat_i in zip(y, y_hat)])
        )  # TODO naive element wise loss computation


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
    arrow_dataset = ArrowDataset.from_dict({"x": X_train, "y": y_train})

    # (Optional) Add the membership information
    ones = [1] * len(arrow_dataset)
    arrow_dataset = arrow_dataset.map(lambda sample: {"member": 1})

    # Function to build dataloader (returns X,y tuples)
    def get_dataloader(arrow_dataset: ArrowDataset, batch_size=32):
        def data_collate(batch: Any) -> ScikitBatchT:  # TODO type the raw Arrow dataset batch ?
            x_batch = torch.stack([item["x"] for item in batch]).numpy()
            y_batch = torch.stack([item["y"] for item in batch]).numpy()
            return x_batch, y_batch

        arrow_dataset = arrow_dataset.with_format("torch")
        return DataLoader(arrow_dataset, batch_size=batch_size, collate_fn=data_collate)  # type: ignore

    # Instanciate Target Model Wrapper
    custom_wrapped_model = ScikitLearnRegressor(user_model)

    ########################### MODEL ACCESS  #############################

    # Loss computation only runs on LossEstimator
    def compute_loss(loss_estimator: LossEstimator, batch: Any):
        return loss_estimator.get_loss(batch)

    # Compute the get_loss
    full_batch: ScikitBatchT = next(iter(get_dataloader(arrow_dataset)))
    full_batch_loss = compute_loss(custom_wrapped_model, full_batch)
    logger.info(f"Loss : {full_batch_loss}")

    ########################### ORIGINAL DATA ACCESS #############################

    def generate_tabular_neighboor(sample):
        sample["x"] = list(np.array(sample["x"]) + np.random.normal())
        return sample

    arrow_dataset_neighboors = arrow_dataset.map(generate_tabular_neighboor, batched=False)
    dataloader_neighboors = get_dataloader(arrow_dataset_neighboors)

    # Compute the get_loss on neighboors
    full_batch: ScikitBatchT = next(iter(dataloader_neighboors))
    full_batch_loss = compute_loss(custom_wrapped_model, full_batch)
    logger.info(f"Loss : {full_batch_loss}")
