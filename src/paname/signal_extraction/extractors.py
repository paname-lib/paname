# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

"""
SignalExtractor aims at abstracting away signal extraction for inference techniques.
SignalExtractor handle the typing of signals to extract from pair model+batch.
Formatting is delegated in signal_utils.py.
"""


from abc import ABC, abstractmethod
from typing import Generic, TypeVar

import numpy as np

from paname.signal_extraction.estimators.base import (
    LogitsAndTrueLabelModelWrapper,
    LogitsModelWrapper,
    LossGradientModelWrapper,
    LossModelWrapper,
    TrueLabelModelWrapper,
)


BatchT = TypeVar("BatchT")
EstimatorT = TypeVar("EstimatorT")


class SignalExtractor(ABC, Generic[BatchT, EstimatorT]):
    """Encapsulates how to extract and format signals from a pair model+batch.
    Attacks leverage SignalExtractor to be as agnostic as possible to the pair model+batch.
    """

    @abstractmethod
    def extract(self, estimator: EstimatorT, batch: BatchT) -> np.ndarray:
        """
        Extracts the signal for a single batch.

        Parameters
        ----------
        estimator : EstimatorT
            Wrapped model.
        batch : BatchT
            Data batch.

        Returns
        -------
        np.ndarray
            Signal on the form of a np.ndarray of shape (batch_size, D)
        """

        pass


## ---------------------------------------------------------
## Batch Data
## ---------------------------------------------------------


class TrueLabelExtractor(SignalExtractor[BatchT, TrueLabelModelWrapper]):
    def extract(self, estimator: TrueLabelModelWrapper, batch: BatchT) -> np.ndarray:
        return estimator.get_true_labels(batch)


## ---------------------------------------------------------
## Raw Signals
## ---------------------------------------------------------


class LossExtractor(SignalExtractor[BatchT, LossModelWrapper]):
    def extract(self, estimator: LossModelWrapper, batch: BatchT) -> np.ndarray:
        return estimator.get_loss(batch)


class LogitsExtractor(SignalExtractor[BatchT, LogitsModelWrapper]):
    def extract(self, estimator: LogitsModelWrapper, batch: BatchT) -> np.ndarray:
        return estimator.get_logits(batch)


class LastLayerGradientExtractor(SignalExtractor[BatchT, LossGradientModelWrapper]):
    def extract(self, estimator: LossGradientModelWrapper, batch: BatchT) -> np.ndarray:
        # Raw last layer gradient shape: (batch_size, out_classes, in_features_last_layer)
        return estimator.get_loss_gradient_wrt_last_layer(batch)


## ---------------------------------------------------------
## Combined Signals
## ---------------------------------------------------------


class TrueClassLogitExtractor(SignalExtractor[BatchT, LogitsAndTrueLabelModelWrapper]):
    """Extracts the logits corresponding to the true labels.
    Used for both RMIA & LiRA."""

    def extract(self, estimator: LogitsAndTrueLabelModelWrapper, batch: BatchT) -> np.ndarray:

        logits = estimator.get_logits(batch)  # (batch_size, n_classes)
        labels = estimator.get_true_labels(batch)  # (batch_size,)

        batch_indices = np.arange(len(logits))
        true_class_logits = logits[batch_indices, labels]

        return true_class_logits
