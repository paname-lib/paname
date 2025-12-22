# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

import json
import logging
import logging.config
from typing import Tuple

import numpy as np
from sklearn.datasets import make_regression
from sklearn.ensemble import RandomForestRegressor

from paname.config import env_config
from paname.estimator.base import BaseEstimator


logging.config.dictConfig(json.loads(env_config.logging_conf_str))
logger = logging.getLogger(name="scripts")


def train_target_model(X, y):  # TODO this is not a dataloader !!!
    target_model = RandomForestRegressor(max_depth=2, random_state=0)
    target_model.fit(X, y)
    return target_model


ScikitLearnRegressorDataBatchFormat = Tuple[np.ndarray, np.ndarray]


class ScikitLearnRegressor(BaseEstimator):
    def __init__(self, model):
        self.model = model

    def get_prediction(self, batch: ScikitLearnRegressorDataBatchFormat) -> np.ndarray:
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

    # Instanciate Model Wrapper
    custom_wrapped_model = ScikitLearnRegressor(user_model)

    ########################### RUN get_prediction #############################

    # Compute the get_prediction
    x_batch: ScikitLearnRegressorDataBatchFormat = X_train, y_train
    full_batch_prediction = custom_wrapped_model.get_prediction(x_batch)
    logger.info(f"Predictions : {full_batch_prediction}")
