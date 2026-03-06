# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

"""Base classes for signal extraction."""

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
        """Extract prediction per sample of the batch.
        NOTE: this is data only (unlike loss, logits that needs model inference ...)
        NOTE: is it classification only ?
        """
        raise NotImplementedError


class LossEstimator(AbstractEstimator, ABC, Generic[BatchT, BatchLossT]):
    """Base class for loss estimators."""

    @abstractmethod
    def get_loss(self, batch: BatchT) -> BatchLossT:
        """Computes the loss for each sample in the batch.
        The result is a 1D array (e.g. ensure reduction=None for torch).
        Note that BatchT are required to incorporate both features & labels to compute the loss.

        Parameters
        ----------
        batch : BatchT
            Input samples.

        Returns
        -------
        batch_loss : BatchLossT
            Loss for each input sample.
        """
        """Computes the loss for each sample in the batch.
        The result is a 1D array (e.g. ensure reduction=None for torch).
        Note that BatchT are required to incorporate both features & labels to compute the loss.

        Parameters
        ----------
        batch : BatchT
            Input samples.

        Returns
        -------
        batch_loss : BatchLossT
            Loss for each input sample.
        """
        raise NotImplementedError


class LogitsEstimator(ABC, Generic[BatchT, BatchLogitsT]):
    """Base class for logits estimators."""

    @abstractmethod
    def get_logits(self, batch: BatchT) -> BatchLogitsT:
        """Computes logits for each sample in the batch.

        Parameters
        ----------
        batch : BatchT
            Input samples.

        Returns
        -------
        batch_logits : BatchLogitsT
            Logits for each input sample.
        """
        """Computes logits for each sample in the batch.

        Parameters
        ----------
        batch : BatchT
            Input samples.

        Returns
        -------
        batch_logits : BatchLogitsT
            Logits for each input sample.
        """
        raise NotImplementedError


class LossGradientEstimator(AbstractEstimator, ABC, Generic[BatchT, BatchLossGradientT]):
    """Base class for loss gradient estimators."""

    @abstractmethod
    def get_loss_gradient_wrt_last_layer(self, batch: BatchT) -> BatchLossGradientT:
        """Computes the gradient of the loss w.r.t. the last layer of the model for each sample in the batch.

        Parameters
        ----------
        batch : BatchT
            Input samples.

        Returns
        -------
        batch_loss_gradient : BatchLossGradientT
            Loss gradient for each input sample.
        """
        """Computes the gradient of the loss w.r.t. the last layer of the model for each sample in the batch.

        Parameters
        ----------
        batch : BatchT
            Input samples.

        Returns
        -------
        batch_loss_gradient : BatchLossGradientT
            Loss gradient for each input sample.
        """
        raise NotImplementedError


## ---------------------------------------------------------
## Combined method Estimator Mixins
## ---------------------------------------------------------


class LogitsAndLabelEstimator(LogitsEstimator, LabelEstimator):
    pass
