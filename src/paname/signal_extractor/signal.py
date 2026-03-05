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

    @abstractmethod
    def extract(self, estimator: Any, batch: BatchT) -> np.ndarray:
        """Extracts the raw signal for a single batch."""
        pass


## ---------------------------------------------------------
## Raw Signals
## ---------------------------------------------------------


class LossExtractor(SignalExtractor[BatchT, LossEstimator]):
    def extract(self, estimator: LossEstimator, batch: BatchT) -> np.ndarray:
        return estimator.get_loss(batch)


class LogitsExtractor(SignalExtractor[BatchT, LogitsEstimator]):
    def extract(self, estimator: LogitsEstimator, batch: BatchT) -> np.ndarray:
        return estimator.get_logits(batch)


class LastLayerGradientExtractor(SignalExtractor[BatchT, LossGradientEstimator]):
    def extract(self, estimator: LossGradientEstimator, batch: BatchT) -> np.ndarray:
        # Raw last layer gradient shape: (batch_size, out_classes, in_features_last_layer)
        return estimator.get_loss_gradient_wrt_last_layer(batch)


## ---------------------------------------------------------
## Combined Signals
## ---------------------------------------------------------


class TrueClassLogitExtractor(SignalExtractor[BatchT, LogitsAndLabelEstimator]):
    """For RMIA/LiRA"""

    def extract(self, estimator: LogitsAndLabelEstimator, batch: BatchT) -> np.ndarray:
        logits = estimator.get_logits(batch)  # (batch_size, n_classes)
        labels = estimator.get_label(batch)  # (batch_size,)

        batch_indices = np.arange(len(logits))
        true_class_logits = logits[batch_indices, labels]

        return true_class_logits
