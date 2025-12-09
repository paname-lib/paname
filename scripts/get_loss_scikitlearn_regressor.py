# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

import json
import logging
import logging.config
from typing import Any, Tuple

import numpy as np
from sklearn.datasets import make_regression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error

from paname.config import env_config
from paname.estimator.base import LossEstimator


logging.config.dictConfig(json.loads(env_config.logging_conf_str))
logger = logging.getLogger(name="scripts")


def train_target_model(X, y):  # TODO this is not a dataloader !!!
    target_model = RandomForestRegressor(max_depth=2, random_state=0)
    target_model.fit(X, y)
    return target_model


# TODO should it be used also in the train / train_shadow / finetune function to get the model ?
ScikitLearnRegressorDataBatchFormat = Tuple[np.ndarray, np.ndarray]


class ScikitLearnRegressionLossEstimator(LossEstimator):

    def __init__(self, model):
        self.metric = mean_squared_error  # TODO user-defined ?
        self.model = model

    def get_loss(self, batch: ScikitLearnRegressorDataBatchFormat) -> np.ndarray:
        """Assumes a batch is consistent with an iteration yield of the associated dataloader.
        User choose what is loss."""

        x, y = batch

        y_hat = self.model.predict(x)
        return np.array(
            [self.metric([y_i], [y_hat_i]) for y_i, y_hat_i in zip(y, y_hat)]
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

    # Instanciate Model Wrapper
    custom_wrapped_model = ScikitLearnRegressionLossEstimator(user_model)

    ########################### RUN get_loss #############################

    # Loss computation only runs on LossEstimator
    from paname.estimator.base import LossEstimator

    def compute_loss(loss_estimator: LossEstimator, batch: Any):
        return loss_estimator.get_loss(batch)

    # Compute the get_loss
    full_batch: ScikitLearnRegressorDataBatchFormat = X_train, y_train
    full_batch_loss = compute_loss(custom_wrapped_model, full_batch)
    logger.info(f"Loss : {full_batch_loss}")
