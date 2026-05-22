# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Protocols for signal extraction capabilities from wrapped models."""
# pylint: disable=redundant-returns-doc
# pylint doesn't handle well protocols so mandatory to disable ellipsis checks and redudants docs

from typing import Protocol, TypeVar


# Data
BatchT = TypeVar("BatchT", contravariant=True)

# Both Data & Model Signal
BatchLabelT = TypeVar("BatchLabelT", covariant=True)  # predicted or true

# Model Signal
BatchLossT = TypeVar("BatchLossT", covariant=True)
BatchLogitsT = TypeVar("BatchLogitsT", covariant=True)
BatchLossGradientT = TypeVar("BatchLossGradientT", covariant=True)
BatchPerplexityT = TypeVar("BatchPerplexityT", covariant=True)
BatchEmbeddingsT = TypeVar("BatchEmbeddingsT", covariant=True)
BatchCausalLogProbsT = TypeVar("BatchCausalLogProbsT", covariant=True)

# Outputs
TextBatchT = TypeVar("TextBatchT", covariant=True)


## ---------------------------------------------------------
## Single method ModelWrapper Protocols
## ---------------------------------------------------------


class TrueLabelModelWrapper(Protocol[BatchT, BatchLabelT]):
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
        ...


class PredictedLabelModelWrapper(Protocol[BatchT, BatchLabelT]):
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
        ...


class LossModelWrapper(Protocol[BatchT, BatchLossT]):
    """Protocol for loss model wrappers."""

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
        ...


class LogitsModelWrapper(Protocol[BatchT, BatchLogitsT]):
    """Protocol for logits model wrappers."""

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
        ...


class LossGradientModelWrapper(Protocol[BatchT, BatchLossGradientT]):
    """Protocol for loss gradient model wrappers."""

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
        ...


class EmbeddingsModelWrapper(Protocol[BatchT, BatchEmbeddingsT]):
    """Protocol for embeddings model wrappers."""

    def get_embeddings(self, batch: BatchT) -> BatchEmbeddingsT:
        """Compute embeddings for each token of each sample in the batch.

        Parameters
        ----------

        batch : BatchT
            Input samples.

        Returns
        -------

        batch_embeddings : BatchEmbeddingsT
            Embeddings for each input sample.
        """
        ...


## ---------------------------------------------------------
## Single method ModelWrapper Protocols - Modality Specific
## ---------------------------------------------------------


class CausalLogProbsModelWrapper(Protocol[BatchT, BatchCausalLogProbsT]):
    """Protocol for causal log probabilities model wrappers."""

    def get_causal_logprobs(self, batch: BatchT) -> BatchCausalLogProbsT:
        """Compute the log probability of each token in a sequence given its previous context, for each sequence in the
        batch.

        Parameters
        ----------

        batch : BatchT
            Input samples.

        Returns
        -------

        batch_causal_logprobs : BatchCausalLogProbsT
            Causal log probabilities for each input sample.
        """
        ...


## ---------------------------------------------------------
## Combined method ModelWrapper Protocols (used for multi-requirements)
## ---------------------------------------------------------

## Classifiers


class LogitsAndTrueLabelModelWrapper(
    LogitsModelWrapper[BatchT, BatchLabelT], TrueLabelModelWrapper[BatchT, BatchLabelT], Protocol[BatchT, BatchLabelT]
):
    """Protocol for models providing access to both logits and ground truth labels."""


class TrueAndPredictedLabelModelWrapper(
    TrueLabelModelWrapper[BatchT, BatchLabelT],
    PredictedLabelModelWrapper[BatchT, BatchLabelT],
    Protocol[BatchT, BatchLabelT],
):
    """Protocol for models providing access to both predicted labels and ground truth labels."""


## LLMs


class CausalLogProbsAndLossLabelModelWrapper(
    CausalLogProbsModelWrapper[BatchT, BatchCausalLogProbsT],
    LossModelWrapper[BatchT, BatchLossT],
    Protocol[BatchT, BatchLossT, BatchCausalLogProbsT],
):
    """Protocol for models providing access to both causal log probabilities and loss."""


class TextGenerationWrapper(Protocol[BatchT, TextBatchT]):

    def generate_text(
        self,
        batch: BatchT | None,
        num_samples: int,
        max_new_tokens: int,
        initial_temp: float,
        final_temp: float | None,
        top_k: int,
    ) -> TextBatchT:
        """
        Generates text either unconditionally (from BOS) or continuing from provided prefixes.
        Supports both fixed and decaying temperature sampling.

        Parameters
        ----------
        batch : BatchT or None, default=None
            If provided, must contain a "text" key with a list of prefixes (prompts).
            If None, generates unconditionally using the model's BOS token.
        num_samples : int, default=1
            If batch is None, this is the total number of samples to generate.
            If batch is provided, this is the number of continuations to generate *per prefix*.
        max_new_tokens : int, default=50
            Maximum number of newly generated tokens (excluding the prompt).
        initial_temp : float, default=1.0
            Starting temperature for sampling.
        final_temp : float | None, default=None
            Final temperature. If None or equal to initial_temp, constant temperature is used.
        top_k : int, default=40
            Top-K sampling parameter. Set to 0 to disable.

        Returns
        -------
        generated_texts : List[str]
            The generated text continuations (excluding the provided prefixes).
        """
        ...
