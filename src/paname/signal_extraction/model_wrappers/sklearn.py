# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

from typing import Protocol, runtime_checkable

import numpy as np

from paname.config import EPSILON
from paname.signal_extraction.model_wrappers.base import (
    LogitsAndTrueLabelModelWrapper,
    LossModelWrapper,
    TrueAndPredictedLabelModelWrapper,
)


ScikitBatch = tuple[np.ndarray, np.ndarray]
BatchLoss = np.ndarray


@runtime_checkable
class SklearnRegressor(Protocol):
    def fit(self, X, y): ...
    def predict(self, X) -> np.ndarray: ...


@runtime_checkable
class SklearnClassifier(Protocol):
    def fit(self, X, y): ...
    def predict_proba(self, X) -> np.ndarray: ...


#### Regression


class ScikitRegressorWrapper(LossModelWrapper[ScikitBatch, BatchLoss]):
    def __init__(self, model: SklearnRegressor):
        self.model = model

    def get_loss(self, batch: ScikitBatch) -> BatchLoss:
        """Computes the loss for each sample in the batch, returned as a 1D array.

        Parameters
        ----------
        batch : tuple[Tensor, Tensor]
            Input samples.
            The first tensor contains the features; the second tensor contains the labels.

        Returns
        -------
        batch_loss : ndarray of shape (n_samples,)
            Loss for each input sample.
        """

        x, y = batch
        y_hat = self.model.predict(x)
        return (y - y_hat) ** 2


#### Classification


class ScikitClassifierWrapper(
    LossModelWrapper[ScikitBatch, BatchLoss],
    LogitsAndTrueLabelModelWrapper[ScikitBatch, np.ndarray],
    TrueAndPredictedLabelModelWrapper[ScikitBatch, np.array],
):

    def __init__(self, model: SklearnClassifier):
        self.model = model

    def get_loss(self, batch: ScikitBatch) -> BatchLoss:
        """Per-sample negative log-likelihood of true labels"""
        x, y = batch
        proba = self.model.predict_proba(x)
        true_class_proba = proba[np.arange(len(y)), y.astype(int)]

        batch_loss = -np.log(np.clip(true_class_proba, EPSILON, None))

        return batch_loss

    def get_logits(self, batch: ScikitBatch) -> np.ndarray:
        x, _ = batch
        proba = self.model.predict_proba(x)
        logits = np.log(proba + EPSILON)
        return logits

    def get_true_labels(self, batch: ScikitBatch) -> np.ndarray:
        _, y = batch
        return y

    def get_predicted_labels(self, batch: ScikitBatch) -> np.ndarray:
        x, _ = batch
        proba = self.model.predict_proba(x)
        predicted_labels = np.argmax(proba, axis=-1)
        return predicted_labels
