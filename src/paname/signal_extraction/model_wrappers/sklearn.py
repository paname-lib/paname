# SPDX-FileCopyrightText: 2026 PANAME Consortium (ANSSI, CNIL, Inria and PEReN)
#
# SPDX-License-Identifier: MIT

"""Model wrappers for scikit-learn regressors and classifiers.

This module provides :class:`SklearnRegressorWrapper` and
:class:`SklearnClassifierWrapper`, which adapt scikit-learn estimators to the
PANAME model-wrapper protocols (loss, logits, true / predicted labels) so that
sklearn-based use cases can be audited.
"""

from typing import Protocol, Self, runtime_checkable

import numpy as np

from paname.config import EPSILON
from paname.signal_extraction.model_wrappers.base import (
    LogitsModelWrapper,
    LossModelWrapper,
    ModelWrapperBase,
    PredictedLabelModelWrapper,
    TrueLabelModelWrapper,
)
from paname.typing import ArraySignalBatch, LabelSignalBatch, ScalarSignalBatch, SklearnBatch


@runtime_checkable
class SklearnRegressor(Protocol):
    """Structural type for scikit-learn regressors (``fit`` / ``predict``)."""

    def fit(self, X: np.ndarray, y: np.ndarray) -> Self:
        """Fit the regressor on the training features and targets."""
        ...

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict a target value for each feature vector in ``X``."""
        ...


@runtime_checkable
class SklearnClassifier(Protocol):
    """Structural type for scikit-learn classifiers (``fit`` / ``predict`` / ``predict_proba``)."""

    def fit(self, X: np.ndarray, y: np.ndarray) -> Self:
        """Fit the classifier on the training features and labels."""
        ...

    def predict_proba(self, X: np.ndarray) -> np.ndarray | list[np.ndarray]:
        """Predict class membership probabilities for each vector in ``X``."""
        ...

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict a class label for each feature vector in ``X``."""
        ...


## ---------------------------------------------------------
## Regression
## ---------------------------------------------------------


class SklearnRegressorWrapper(ModelWrapperBase, LossModelWrapper[SklearnBatch]):
    """Wraps a scikit-learn regressor to expose its per-sample squared-error loss."""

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
    ModelWrapperBase,
    # Available signals
    LogitsModelWrapper[SklearnBatch],
    LossModelWrapper[SklearnBatch],
    # Classifier
    PredictedLabelModelWrapper[SklearnBatch],
    TrueLabelModelWrapper[SklearnBatch],
):
    """Wraps a scikit-learn classifier to expose loss, logits and true / predicted labels."""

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
        """Return the (pseudo-)logits of the batch as the log class probabilities.

        Parameters
        ----------
        batch : SklearnBatch
            The features (first element) are used to obtain the class probabilities.

        Returns
        -------
        ArraySignalBatch
            Log of the clipped class probabilities. Shape ``(batch_size, n_classes)``.
        """
        x, _ = batch
        proba = self.model.predict_proba(x)
        logits = np.log(np.clip(proba, EPSILON, 1.0))
        return logits

    def get_true_labels(self, batch: SklearnBatch) -> LabelSignalBatch:
        """Return the true labels carried in the batch.

        Parameters
        ----------
        batch : SklearnBatch
            The labels are the second element of the batch.

        Returns
        -------
        LabelSignalBatch
            One true label per sample. Shape ``(batch_size,)``.
        """
        _, y = batch
        return y

    def get_predicted_labels(self, batch: SklearnBatch) -> LabelSignalBatch:
        """Return the labels predicted by the classifier for the batch.

        Parameters
        ----------
        batch : SklearnBatch
            The features (first element) are used to obtain the predictions.

        Returns
        -------
        LabelSignalBatch
            One predicted label per sample. Shape ``(batch_size,)``.
        """
        x, _ = batch
        return self.model.predict(x)
