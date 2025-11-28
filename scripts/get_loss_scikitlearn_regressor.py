# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

from typing import Tuple

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error


def train_target_model(X, y):
    target_model = RandomForestRegressor(max_depth=2, random_state=0)
    target_model.fit(X, y)
    return target_model


class ScikitLearnRegressor:
    def __init__(self, model):
        self.metric = mean_squared_error
        self.model = model

    def get_loss(self, batch: Tuple[np.ndarray]) -> np.ndarray:
        """Assumes a batch is consistent with an iteration yield of the associated dataloader"""
        x, y = batch
        y_hat = self.model.predict(x)
        return np.array(
            [self.metric([y_i], [y_hat_i]) for y_i, y_hat_i in zip(y, y_hat)]
        )  # TODO naive element wise loss computation


if __name__ == "__main__":

    ########################### USER USE-CASE #############################

    # Full data distribution
    from sklearn.datasets import make_regression

    X, y = make_regression(random_state=42)

    # Model
    model = train_target_model(X, y)

    ########################### USER DEFINED : Paname Adapters #############################

    # /!\ It assumes PyTorchVisionEstimator.get_loss(batch) handles batches from the DATALOADER

    # Instanciate Model Wrapper
    wrapped_target_model = ScikitLearnRegressor(model)

    ########################### RUN get_loss #############################

    # Compute the get_loss
    batch = X, y
    loss = wrapped_target_model.get_loss(batch)

    print(f"Loss : {loss}")
