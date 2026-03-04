# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

from abc import ABC, abstractmethod
from typing import Generic, TypeVar


BatchT = TypeVar("BatchT")
BatchLabelT = TypeVar("BatchLabelT")
BatchLossT = TypeVar("BatchLossT")
BatchLogitsT = TypeVar("BatchLogitsT")
BatchLossGradientT = TypeVar("BatchLossGradientT")


class AbstractEstimator(ABC):
    pass


## ---------------------------------------------------------
## Single method Estimator Mixins
## ---------------------------------------------------------


class LabelEstimator(AbstractEstimator, ABC, Generic[BatchT, BatchLabelT]):
    @abstractmethod
    def get_label(self, batch: BatchT) -> BatchLabelT:
        """Computes prediction per sample of the batch.
        NOTE: this is data only (unlike loss, logits that needs model inference ...)
        NOTE: is it classification only ?
        """
        raise NotImplementedError


class LossEstimator(AbstractEstimator, ABC, Generic[BatchT, BatchLossT]):

    @abstractmethod
    def get_loss(self, batch: BatchT) -> BatchLossT:
        """Computes loss per sample of the batch, returned as a 1D array (e.g. ensure reduction=None for torch).
        Note that BatchT are required to incorporate both features & labels to compute the loss."""
        raise NotImplementedError


class LogitsEstimator(AbstractEstimator, ABC, Generic[BatchT, BatchLogitsT]):

    @abstractmethod
    def get_logits(self, batch: BatchT) -> BatchLogitsT:
        raise NotImplementedError


class LossGradientEstimator(AbstractEstimator, ABC, Generic[BatchT, BatchLossGradientT]):

    @abstractmethod
    def get_loss_gradient_wrt_last_layer(self, batch: BatchT) -> BatchLossGradientT:
        """Computes loss  gradient per sample of the batch wrt the model's last layer."""
        raise NotImplementedError


## ---------------------------------------------------------
## Combined method Estimator Mixins
## ---------------------------------------------------------


class LogitsAndLabelEstimator(LogitsEstimator, LabelEstimator):
    pass
