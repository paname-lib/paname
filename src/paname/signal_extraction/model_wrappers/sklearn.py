# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

from typing import Protocol, Self, runtime_checkable

import numpy as np

from paname.config import EPSILON
from paname.signal_extraction.model_wrappers.base import (
    LogitsModelWrapper,
    LossModelWrapper,
    PredictedLabelModelWrapper,
    TrueLabelModelWrapper,
)
from paname.typing import ArraySignalBatch, LabelSignalBatch, ScalarSignalBatch, SklearnBatch


@runtime_checkable
class SklearnRegressor(Protocol):
    def fit(self, X: np.ndarray, y: np.ndarray) -> Self: ...
    def predict(self, X: np.ndarray) -> np.ndarray: ...


@runtime_checkable
class SklearnClassifier(Protocol):
    def fit(self, X: np.ndarray, y: np.ndarray) -> Self: ...
    def predict_proba(self, X: np.ndarray) -> np.ndarray | list[np.ndarray]: ...
    def predict(self, X: np.ndarray) -> np.ndarray: ...


## ---------------------------------------------------------
## Regression
## ---------------------------------------------------------


class SklearnRegressorWrapper(LossModelWrapper[SklearnBatch]):
    def __init__(self, model: SklearnRegressor):
        self.model = model

    def get_loss(self, batch: SklearnBatch) -> ScalarSignalBatch:
        """Computes the loss for each sample in the batch, returned as a 1D array.

        Parameters
        ----------
        batch : SklearnBatch
            Input samples.
            The first tensor contains the features; the second tensor contains the labels.

        Returns
        -------
        ScalarSignalBatch
            Loss for each input sample.
        """

        x, y = batch
        y_hat = self.model.predict(x)
        return (y - y_hat) ** 2


## ---------------------------------------------------------
## Classification
## ---------------------------------------------------------


class SklearnClassifierWrapper(
    # Available signals
    LogitsModelWrapper[SklearnBatch],
    LossModelWrapper[SklearnBatch],
    # Classifier
    PredictedLabelModelWrapper[SklearnBatch],
    TrueLabelModelWrapper[SklearnBatch],
):
    def __init__(self, model: SklearnClassifier):
        self.model = model

    def get_loss(self, batch: SklearnBatch) -> ScalarSignalBatch:
        """Per-sample negative log-likelihood of true labels"""
        x, y = batch
        proba = self.model.predict_proba(x)

        if isinstance(proba, list):
            raise ValueError("Multi-output classifiers are not supported.")

        true_class_proba = proba[np.arange(len(y)), y.astype(int)]

        batch_loss = -np.log(np.clip(true_class_proba, EPSILON, None))

        return batch_loss

    def get_logits(self, batch: SklearnBatch) -> ArraySignalBatch:
        x, _ = batch
        proba = self.model.predict_proba(x)
        logits = np.log(np.clip(proba, EPSILON, 1.0))
        return logits

    def get_true_labels(self, batch: SklearnBatch) -> LabelSignalBatch:
        _, y = batch
        return y

    def get_predicted_labels(self, batch: SklearnBatch) -> LabelSignalBatch:
        x, _ = batch
        return self.model.predict(x)
