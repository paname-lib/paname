# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

"""Base classes for signal extraction."""

from abc import ABC, abstractmethod
from typing import Generic, TypeVar


BatchT = TypeVar("BatchT")
BatchLabelsT = TypeVar("BatchLabelsT")
BatchLossT = TypeVar("BatchLossT")  # TODO type to 1D np.ndarray directly ?
BatchLogitsT = TypeVar("BatchLogitsT")
BatchLossGradientT = TypeVar("BatchLossGradientT")


class TrueLabelsEstimator(ABC, Generic[BatchT, BatchLabelsT]):
    """Base class for labels estimators."""

    @abstractmethod
    def get_true_labels(self, batch: BatchT) -> BatchLabelsT:
        """Get the true labels for each sample in the batch. No need for model inference.
        The result is a 1D array.

        Parameters
        ----------
        batch : BatchT
            Input samples.

        Returns
        -------
        batch_labels : BatchLabelsT
            Labels for each input sample.
        """
        raise NotImplementedError


class PredictedLabelsEstimator(ABC, Generic[BatchT, BatchLabelsT]):
    """Base class for labels estimators."""

    @abstractmethod
    def get_predicted_labels(self, batch: BatchT) -> BatchLabelsT:
        """Computes the labels for each sample in the batch.
        The result is a 1D array.

        Parameters
        ----------
        batch : BatchT
            Input samples.

        Returns
        -------
        batch_labels : BatchLabelsT
            Labels for each input sample.
        """
        raise NotImplementedError


class LossEstimator(ABC, Generic[BatchT, BatchLossT]):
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
        raise NotImplementedError


class LossGradientEstimator(ABC, Generic[BatchT, BatchLossGradientT]):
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
        raise NotImplementedError


# Combined


class LabelsEstimator(TrueLabelsEstimator, PredictedLabelsEstimator, Generic[BatchT, BatchLabelsT]):
    pass
