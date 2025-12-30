# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

"""Signal extractors for MIA attacks.

Signal extractors abstract the process of extracting signals (loss, logits, embeddings)
from batches for use in MIA scoring.
"""

from collections.abc import Sequence
from typing import Protocol, TypeVar

from paname.estimator.base import LogitsEstimator, LossEstimator


BatchT = TypeVar("BatchT")
SignalT = TypeVar("SignalT", covariant=True)


class SignalExtractor(Protocol[BatchT, SignalT]):
    """Protocol for extracting signals from batches.

    Signal extractors provide a unified interface for obtaining different types
    of signals (loss, logits, embeddings) from model estimators.
    """

    def extract(self, batch: BatchT) -> Sequence[SignalT]:
        """Extract signals from a batch.

        Args:
            batch: A batch of data

        Returns:
            Sequence of signals, one per sample in the batch
        """
        ...


class LossSignalExtractor:
    """Extract loss signals using a LossEstimator.

    This is the most common signal type for MIA attacks.
    """

    def __init__(self, estimator: LossEstimator):
        """Initialize with a loss estimator.

        Args:
            estimator: Estimator that can compute losses
        """
        self._estimator = estimator

    def extract(self, batch: BatchT) -> Sequence[float]:
        """Extract loss values from a batch.

        Args:
            batch: A batch of data

        Returns:
            Sequence of loss values, one per sample
        """
        return self._estimator.get_loss(batch)


class LogitsSignalExtractor:
    """Extract logits signals using a LogitsEstimator.

    Used for attacks like RMIA that operate on model logits.
    """

    def __init__(self, estimator: LogitsEstimator):
        """Initialize with a logits estimator.

        Args:
            estimator: Estimator that can compute logits
        """
        self._estimator = estimator

    def extract(self, batch: BatchT):
        """Extract logits from a batch.

        Args:
            batch: A batch of data

        Returns:
            Logits for the batch (format depends on estimator)
        """
        return self._estimator.get_logits(batch)
