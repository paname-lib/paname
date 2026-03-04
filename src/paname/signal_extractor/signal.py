# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT


from abc import ABC, abstractmethod
from typing import Any, Generic, TypeVar

import numpy as np

from paname.signal_extractor.base import LogitsAndLabelEstimator, LogitsEstimator, LossEstimator


BatchT = TypeVar("BatchT")


class SignalExtractor(ABC, Generic[BatchT]):
    """Encapsulates how to extract and format signals from a model for an attack.
    TODO add formatting Shadow/Target ?
    """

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


class LossSignal(SignalExtractor[BatchT]):
    def extract(self, estimator: LossEstimator, batch: BatchT) -> np.ndarray:
        return estimator.get_loss(batch)


class LogitsSignal(SignalExtractor[BatchT]):
    def extract(self, estimator: LogitsEstimator, batch: BatchT) -> np.ndarray:
        return estimator.get_logits(batch)


class LastLayerGradientSignal(SignalExtractor[BatchT]):
    def extract(self, estimator: Any, batch: BatchT) -> np.ndarray:

        # Raw last layer gradient shape: (batch_size, out_classes, in_features_last_layer)
        raw_last_layer_grads = estimator.get_loss_gradient_wrt_last_layer(batch)

        # Flatten (batch_size, out_classes, in_features_last_layer)
        # to      (batch_size, out_classes * in_features_last_layer)
        batch_size = raw_last_layer_grads.shape[0]
        return raw_last_layer_grads.reshape(batch_size, -1)


## ---------------------------------------------------------
## Complex / Combined Signals
## ---------------------------------------------------------


class TrueClassLogitSignal(SignalExtractor[BatchT]):
    """For RMIA/LiRA"""

    def extract(self, estimator: LogitsAndLabelEstimator, batch: BatchT) -> np.ndarray:
        logits = estimator.get_logits(batch)  # (batch_size, n_classes)
        labels = estimator.get_label(batch)  # (batch_size,)

        batch_indices = np.arange(len(logits))
        true_class_logits = logits[batch_indices, labels]

        return true_class_logits
