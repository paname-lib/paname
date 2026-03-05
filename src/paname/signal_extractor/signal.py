# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

"""
SignalExtractor handle the typing of signals to extract from pair model+batch, as well as the formatting to np.ndarray.
Np.ndarrays can then be used by attacks, agnostic of the pair model+batch.

NOTE: In the future, will we need to define operators on Signals ?
(For now we can do it on the output np.ndarray directly)
"""


from abc import ABC, abstractmethod
from typing import Any, Generic, TypeVar

import numpy as np

from paname.signal_extractor.base import LogitsAndLabelEstimator, LogitsEstimator, LossEstimator, LossGradientEstimator


BatchT = TypeVar("BatchT")
EstimatorT = TypeVar("EstimatorT")


class SignalExtractor(ABC, Generic[BatchT, EstimatorT]):
    """Encapsulates how to extract and format signals from a pair model+batch.
    Attacks leverage SignalExtractor to be as agnostic as possible to the pair model+batch.
    """

    required_estimator_type: type[EstimatorT]

    def validate_estimator(self, estimator: Any) -> None:
        """Runtime validation (in addition to static typing) to ensure the estimator supports the required signal."""
        if not isinstance(estimator, self.required_estimator_type):
            raise TypeError(
                f"{self.__class__.__name__} requires estimator to be of type "
                f"{self.required_estimator_type.__name__}, got {type(estimator).__name__}."
            )

    @abstractmethod
    def extract(self, estimator: Any, batch: BatchT) -> np.ndarray:
        """Extracts the raw signal for a single batch."""
        pass

    def format_shadow_signals(self, signals: np.ndarray) -> np.ndarray:
        """
        Default formatting for shadow pool signals, when using attack models.
        Flatten (n_models, n_samples, *features) to 2D (n_models * n_samples, features_flat).
        """
        n_models, n_samples = signals.shape[0], signals.shape[1]
        return signals.reshape(n_models * n_samples, -1)

    def format_target_signals(self, signals: np.ndarray) -> np.ndarray:
        """
        Default formatting for target batch signals.
        Flatten (batch_size, *features) to 2D (batch_size, features_flat).
        """
        batch_size = signals.shape[0]
        return signals.reshape(batch_size, -1)


## ---------------------------------------------------------
## Raw Signals
## ---------------------------------------------------------


class LossSignal(SignalExtractor[BatchT, LossEstimator]):
    required_estimator_type = LossEstimator

    def extract(self, estimator: LossEstimator, batch: BatchT) -> np.ndarray:
        return estimator.get_loss(batch)


class LogitsSignal(SignalExtractor[BatchT, LogitsEstimator]):
    required_estimator_type = LogitsEstimator

    def extract(self, estimator: LogitsEstimator, batch: BatchT) -> np.ndarray:
        return estimator.get_logits(batch)


class LastLayerGradientSignal(SignalExtractor[BatchT, LossGradientEstimator]):
    required_estimator_type = LossGradientEstimator

    def extract(self, estimator: LossGradientEstimator, batch: BatchT) -> np.ndarray:
        # Raw last layer gradient shape: (batch_size, out_classes, in_features_last_layer)
        return estimator.get_loss_gradient_wrt_last_layer(batch)


## ---------------------------------------------------------
## Combined Signals
## ---------------------------------------------------------


class TrueClassLogitSignal(SignalExtractor[BatchT, LogitsAndLabelEstimator]):
    """For RMIA/LiRA"""

    required_estimator_type = LogitsAndLabelEstimator

    def extract(self, estimator: LogitsAndLabelEstimator, batch: BatchT) -> np.ndarray:
        logits = estimator.get_logits(batch)  # (batch_size, n_classes)
        labels = estimator.get_label(batch)  # (batch_size,)

        batch_indices = np.arange(len(logits))
        true_class_logits = logits[batch_indices, labels]

        return true_class_logits
