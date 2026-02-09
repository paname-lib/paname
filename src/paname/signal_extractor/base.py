# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

from abc import ABC, abstractmethod
from typing import Generic, TypeVar


BatchT = TypeVar("BatchT")
BatchLossT = TypeVar("BatchLossT")  # TODO type to 1D np.ndarray directly ?
BatchLogitsT = TypeVar("BatchLogitsT")
BatchLabelsT = TypeVar("BatchLabelsT")
BatchLossGradientT = TypeVar("BatchLossGradientT")


class LossEstimator(ABC, Generic[BatchT, BatchLossT]):

    @abstractmethod
    def get_loss(self, batch: BatchT) -> BatchLossT:
        """Computes loss per sample of the batch, returned as a 1D array (e.g. ensure reduction=None for torch).
        Note that BatchT are required to incorporate both features & labels to compute the loss."""
        raise NotImplementedError


class LogitsEstimator(ABC, Generic[BatchT, BatchLogitsT]):

    @abstractmethod
    def get_logits(self, batch: BatchT) -> BatchLogitsT:
        raise NotImplementedError


class LabelExtractor(ABC, Generic[BatchT, BatchLabelsT]):
    # TODO clarify/distinguish what is regression and classification ?

    @abstractmethod
    def get_labels(self, batch: BatchT) -> BatchLabelsT:
        """Extracts the true labels from a batch."""
        raise NotImplementedError


class LossGradientEstimator(ABC, Generic[BatchT, BatchLossGradientT]):

    @abstractmethod
    def get_loss_gradient_wrt_last_layer(self, batch: BatchT) -> BatchLossGradientT:
        """Computes loss  gradient per sample of the batch wrt the model's last layer."""
        raise NotImplementedError
