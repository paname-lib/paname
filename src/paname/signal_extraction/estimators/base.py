# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

"""Mixins for signal extraction capabilities from wrapped models."""

from abc import ABC, abstractmethod
from typing import Generic, TypeVar


# Data
BatchT = TypeVar("BatchT")

# Both Data & Model Signal
BatchLabelT = TypeVar("BatchLabelT")  # predicted or true

# Model Signal
BatchLossT = TypeVar("BatchLossT")
BatchLogitsT = TypeVar("BatchLogitsT")
BatchLossGradientT = TypeVar("BatchLossGradientT")
BatchPerplexityT = TypeVar("BatchPerplexityT")


class AbstractEstimator(ABC):
    pass


## ---------------------------------------------------------
## Single method Estimator Mixins
## ---------------------------------------------------------

# TODO regroup TrueLabel and PredictedLabel estimator ? Since it corresponds to a single case in practice.


class TrueLabelEstimator(AbstractEstimator, ABC, Generic[BatchT, BatchLabelT]):
    @abstractmethod
    def get_true_label(self, batch: BatchT) -> BatchLabelT:
        """Extract true label per sample of the batch. Data-only, no need for model inference. Classifier only.

        Parameters
        ----------
        batch : BatchT
            Input samples.

        Returns
        -------
        batch_label : BatchLabelT
            Label for each input sample.
        """

        raise NotImplementedError


class PredictedLabelEstimator(AbstractEstimator, ABC, Generic[BatchT, BatchLabelT]):
    @abstractmethod
    def get_predicted_label(self, batch: BatchT) -> BatchLabelT:
        """Extract predicted label per sample of the batch. Data-only. Classifier only.

        Parameters
        ----------
        batch : BatchT
            Input samples.

        Returns
        -------
        batch_label : BatchLabelT
            Label for each input sample.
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
        raise NotImplementedError


class LogitsEstimator(AbstractEstimator, ABC, Generic[BatchT, BatchLogitsT]):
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
        raise NotImplementedError


## ---------------------------------------------------------
## Single method Estimator Mixins - Modality Specific
## ---------------------------------------------------------


class PerplexityEstimator(AbstractEstimator, ABC, Generic[BatchT, BatchPerplexityT]):
    """Base class for perplexity estimators."""

    @abstractmethod
    def get_perplexity(self, batch: BatchT) -> BatchPerplexityT:
        """Computes perplexity for each tokens of each sentence in the batch.

        Parameters
        ----------
        batch : BatchT
            Input samples.

        Returns
        -------
        batch_perplexity : BatchPerplexityT
            Perplexity for each input sample.
        """
        raise NotImplementedError


## ---------------------------------------------------------
## Combined method Estimator Mixins
## ---------------------------------------------------------


class LabelEstimator(PredictedLabelEstimator, TrueLabelEstimator, Generic[BatchT, BatchLabelT]):
    pass


class LogitsAndTrueLabelEstimator(LogitsEstimator, TrueLabelEstimator, Generic[BatchT, BatchLabelT]):
    pass
