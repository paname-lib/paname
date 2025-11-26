# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

from typing import Any, Literal

import numpy as np
import sklearn.metrics as skm
from sklearn.base import is_classifier, is_regressor
from sklearn.utils.validation import check_is_fitted

from paname.estimator.base_estimator import WrappedTargetModel
from paname.estimator.modelaccess_mixins import ClosedWeightsModelMixin


MLTaskType = Literal["classifier", "regressor"]


class ScikitLearnEstimator(ClosedWeightsModelMixin, WrappedTargetModel):

    def __init__(self, model):

        self.model = model
        self._ml_task_type: MLTaskType = self._infer_ml_task_type()
        self._has_decision_function = hasattr(self.model, "decision_function")

    def _infer_ml_task_type(self) -> MLTaskType:
        if is_classifier(self.model):
            return "classifier"
        elif is_regressor(self.model):
            return "regressor"
        else:
            raise ValueError(f"Unsupported model type: {type(self.model)}")

    def _check_fitted(self):
        """Check if the model is fitted."""
        check_is_fitted(self.model)

    def _prepare_input(self, X):

        X_array = np.asarray(X)
        # Ensure 2D array (add batch dimension if needed)
        if X_array.ndim == 1:
            X_array = X_array.reshape(1, -1)
        return X_array

    ## Model access methods

    def _check_input_shape(self, X):
        """Check if the input shape is valid."""

        # Only handles 2D arrays
        X_array = np.asarray(X)
        if X_array.ndim not in [1, 2]:
            raise ValueError(f"Input must be a 1D or 2D array. Got {X_array.ndim}D array.")

        # TODO check for y too ?

    def get_probabilities(self, x: np.ndarray) -> np.ndarray:

        self._check_fitted()
        self._check_input_shape(x)

        # Preprocessing
        x_array = self._prepare_input(x)

        if self._ml_task_type == "classifier":
            if hasattr(self.model, "predict_proba"):
                proba = self.model.predict_proba(x_array)
                return proba
            else:
                raise NotImplementedError("predict_proba is not available for this model.")
        else:
            raise NotImplementedError("get_proba not available for regressors.")

    def get_logits(self, x: np.ndarray) -> np.ndarray:

        self._check_fitted()
        self._check_input_shape(x)

        # Preprocessing
        x_array = self._prepare_input(x)

        if self._ml_task_type == "classifier":
            # Try to use decision_function if available (SVM, logistic regression, etc.)
            if self._has_decision_function:
                logits = self.model.decision_function(x_array)
                # decision_function can return 1D for binary classification
                # Ensure 2D output for consistency
                if logits.ndim == 1:
                    logits = logits.reshape(-1, 1)
                return logits
            else:
                # Derive logits from probabilities
                # For multi-class, logits are typically log(probabilities)
                # For binary, we can use log-odds
                proba = self.get_probabilities(x_array)
                # Avoid numerical issues with log(0)
                proba = np.clip(proba, 1e-15, 1 - 1e-15)

                if proba.shape[1] == 2:
                    # Binary classification: use log-odds
                    logits = np.log(proba[:, 1] / proba[:, 0])
                    logits = logits.reshape(-1, 1)
                else:
                    # Multi-class: use log of probabilities
                    logits = np.log(proba)
                return logits
        else:
            raise NotImplementedError("get_logits not available for regressors.")

    def get_loss(self, x: Any, y: Any = None) -> np.ndarray:

        assert y is not None

        self._check_fitted()
        self._check_input_shape(x)

        X_array = self._prepare_input(x)

        # Reshape y
        if y is None:
            raise ValueError(
                "Labels (y) are required to compute loss. Provide y as second argument or pass (X, y) tuple."
            )

        # Preprocess y
        y_array = np.asarray(y)
        if y_array.ndim == 0:
            y_array = y_array.reshape(1)
        one_hot_y = np.eye(len(self.model.classes_))[y_array]

        if self._ml_task_type == "classifier":
            # Compute cross-entropy loss
            proba = self.get_probabilities(X_array)

            return np.array(
                [
                    skm.log_loss(sample_one_hot_y, sample_proba)
                    for (sample_one_hot_y, sample_proba) in zip(one_hot_y, proba)
                ]
            )

        elif self._ml_task_type == "regressor":
            raise NotImplementedError("Loss computation not implemented for regressors.")
        else:
            raise NotImplementedError("Loss computation not implemented for this model type.")
