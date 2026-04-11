# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Mixins for signal extraction capabilities from wrapped models."""

from abc import ABC, abstractmethod
from typing import Generic, Optional, TypeVar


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

# Outputs

TextBatchT = TypeVar("TextBatchT")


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


class TextGenerationWrapper(AbstractModelWrapper, ABC, Generic[BatchT, TextBatchT]):

    @abstractmethod
    def generate_text(
        self,
        batch: Optional[BatchT],
        num_samples: int,
        max_new_tokens: int,
        initial_temp: float,
        final_temp: Optional[float],
        top_k: int,
    ) -> TextBatchT:
        """
        Generates text either unconditionally (from BOS) or continuing from provided prefixes.
        Supports both fixed and decaying temperature sampling.

        Parameters
        ----------
        batch : Optional[HuggingfaceBatch], default=None
            If provided, must contain a "text" key with a list of prefixes (prompts).
            If None, generates unconditionally using the model's BOS token.
        num_samples : int, default=1
            If batch is None, this is the total number of samples to generate.
            If batch is provided, this is the number of continuations to generate *per prefix*.
        max_new_tokens : int, default=50
            Maximum number of newly generated tokens (excluding the prompt).
        initial_temp : float, default=1.0
            Starting temperature for sampling.
        final_temp : Optional[float], default=None
            Final temperature. If None or equal to initial_temp, constant temperature is used.
        top_k : int, default=40
            Top-K sampling parameter. Set to 0 to disable.

        Returns
        -------
        generated_texts : List[str]
            The generated text continuations (excluding the provided prefixes).
        """
        raise NotImplementedError


class TrueAndPredictedLabelModelWrapper(
    TrueLabelModelWrapper, PredictedLabelModelWrapper, Generic[BatchT, BatchLabelT]
):
    pass
