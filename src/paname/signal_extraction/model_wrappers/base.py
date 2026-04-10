# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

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
BatchEmbeddingsT = TypeVar("BatchEmbeddingsT")
BatchCausalProbsT = TypeVar("BatchCausalProbsT")


class AbstractModelWrapper(ABC):
    pass


## ---------------------------------------------------------
## Single method ModelWrapper Mixins
## ---------------------------------------------------------

# TODO regroup TrueLabel and PredictedLabel Model Wrapper ? Since it corresponds to a single case in practice.


class TrueLabelModelWrapper(AbstractModelWrapper, ABC, Generic[BatchT, BatchLabelT]):
    @abstractmethod
    def get_true_labels(self, batch: BatchT) -> BatchLabelT:
        """Extract true labels per sample of the batch.

        Data-only, no need for model inference. Classifier only.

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


class PredictedLabelModelWrapper(AbstractModelWrapper, ABC, Generic[BatchT, BatchLabelT]):
    @abstractmethod
    def get_predicted_labels(self, batch: BatchT) -> BatchLabelT:
        """Extract predicted labels per sample of the batch.

        Data-only. Classifier only.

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


class LossModelWrapper(AbstractModelWrapper, ABC, Generic[BatchT, BatchLossT]):
    """Base class for loss model wrappers."""

    @abstractmethod
    def get_loss(self, batch: BatchT) -> BatchLossT:
        """Compute the loss for each sample in the batch.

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


class LogitsModelWrapper(AbstractModelWrapper, ABC, Generic[BatchT, BatchLogitsT]):
    """Base class for logits model wrappers."""

    @abstractmethod
    def get_logits(self, batch: BatchT) -> BatchLogitsT:
        """Compute logits for each sample in the batch.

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


class LossGradientModelWrapper(AbstractModelWrapper, ABC, Generic[BatchT, BatchLossGradientT]):
    """Base class for loss gradient model wrappers."""

    @abstractmethod
    def get_loss_gradient_wrt_last_layer(self, batch: BatchT) -> BatchLossGradientT:
        """Compute the gradient of the loss w.r.t. the last layer for each sample in the batch.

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


class PerplexityModelWrapper(AbstractModelWrapper, ABC, Generic[BatchT, BatchPerplexityT]):
    """Base class for perplexity model wrappers."""

    @abstractmethod
    def get_perplexity(self, batch: BatchT) -> BatchPerplexityT:
        """Compute perplexity for each token of each sample in the batch.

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


class EmbeddingsModelWrapper(AbstractModelWrapper, ABC, Generic[BatchT, BatchEmbeddingsT]):
    """Base class for perplexity model wrappers."""

    @abstractmethod
    def get_embeddings(self, batch: BatchT) -> BatchEmbeddingsT:
        """Compute embeddings for each token of each sample in the batch.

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
## Single method ModelWrapper Mixins - Modality Specific
## ---------------------------------------------------------


class CausalProbsModelWrapper(AbstractModelWrapper, ABC, Generic[BatchT, BatchCausalProbsT]):
    """Base class for causal probabilities model wrappers."""

    @abstractmethod
    def get_causal_probs(self, batch: BatchT) -> BatchCausalProbsT:
        """Compute the probability of each token in a sequence given its previous context, for each sequence in the
        batch.

        Parameters
        ----------

        batch : BatchT
            Input samples.

        Returns
        -------

        batch_causal_probs : BatchCausalProbsT
            Causal probabilities for each input sample.
        """
        raise NotImplementedError


## ---------------------------------------------------------
## Combined method ModelWrapper Mixins
## ---------------------------------------------------------


class LogitsAndTrueLabelModelWrapper(LogitsModelWrapper, TrueLabelModelWrapper, Generic[BatchT, BatchLabelT]):
    pass


class TrueAndPredictedLabelModelWrapper(
    TrueLabelModelWrapper, PredictedLabelModelWrapper, Generic[BatchT, BatchLabelT]
):
    pass
