# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

from abc import ABC, abstractmethod
from typing import Generic, TypeVar


BatchT = TypeVar("BatchT")
BatchPredictionT = TypeVar("BatchPredictionT")
BatchLossT = TypeVar("BatchLossT")
BatchLogitsT = TypeVar("BatchLogitsT")
BatchLossGradientT = TypeVar("BatchLossGradientT")


class AbstractSignalExtractor(ABC):
    pass


class PredictionSignalExtractor(AbstractSignalExtractor, ABC, Generic[BatchT, BatchPredictionT]):
    @abstractmethod
    def get_prediction(self, batch: BatchT) -> BatchPredictionT:
        """Computes prediction per sample of the batch.
        NOTE: split between regression & classification prediction ?
        """
        raise NotImplementedError


class LossSignalExtractor(AbstractSignalExtractor, ABC, Generic[BatchT, BatchLossT]):

    @abstractmethod
    def get_loss(self, batch: BatchT) -> BatchLossT:
        """Computes loss per sample of the batch, returned as a 1D array (e.g. ensure reduction=None for torch).
        Note that BatchT are required to incorporate both features & labels to compute the loss."""
        raise NotImplementedError


class LogitsSignalExtractor(AbstractSignalExtractor, ABC, Generic[BatchT, BatchLogitsT]):

    @abstractmethod
    def get_logits(self, batch: BatchT) -> BatchLogitsT:
        raise NotImplementedError


class LossGradientSignalExtractor(AbstractSignalExtractor, ABC, Generic[BatchT, BatchLossGradientT]):

    @abstractmethod
    def get_loss_gradient_wrt_last_layer(self, batch: BatchT) -> BatchLossGradientT:
        """Computes loss  gradient per sample of the batch wrt the model's last layer."""
        raise NotImplementedError
