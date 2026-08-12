# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Protocols for signal extraction capabilities from wrapped models."""
# pylint: disable=redundant-returns-doc
# pylint doesn't handle well protocols so mandatory to disable ellipsis checks and redudants docs

from typing import Protocol

from paname.typing import (
    ArraySignalBatch,
    BatchT_contra,
    LabelSignalBatch,
    RaggedArraySignalBatch,
    ScalarSignalBatch,
    TextBatch,
)


## ---------------------------------------------------------
## Single method ModelWrapper Protocols
## ---------------------------------------------------------


class TrueLabelModelWrapper(Protocol[BatchT_contra]):
    def get_true_labels(self, batch: BatchT_contra) -> LabelSignalBatch:
        """Extract true labels per sample of the batch.

        Data-only, no need for model inference. Classifier only.

        Parameters
        ----------

        batch : BatchT
            Input samples.

        Returns
        -------

        LabelSignalBatch
            Label for each input sample.
        """
        ...


class PredictedLabelModelWrapper(Protocol[BatchT_contra]):
    def get_predicted_labels(self, batch: BatchT_contra) -> LabelSignalBatch:
        """Extract predicted labels per sample of the batch.

        Data-only. Classifier only.

        Parameters
        ----------

        batch : BatchT
            Input samples.

        Returns
        -------

        LabelSignalBatch
            Label for each input sample.
        """
        ...


class LossModelWrapper(Protocol[BatchT_contra]):
    """Protocol for loss model wrappers."""

    def get_loss(self, batch: BatchT_contra) -> ScalarSignalBatch:
        """Compute the loss for each sample in the batch.

        The result is a 1D array (e.g. ensure reduction=None for torch).
        Note that BatchT are required to incorporate both features & labels to compute the loss.

        Parameters
        ----------

        batch : BatchT
            Input samples.

        Returns
        -------

        ScalarSignalBatch
            Loss for each input sample.
        """
        ...


class LogitsModelWrapper(Protocol[BatchT_contra]):
    """Protocol for logits model wrappers."""

    def get_logits(self, batch: BatchT_contra) -> ArraySignalBatch:
        """Compute logits for each sample in the batch.

        Parameters
        ----------

        batch : BatchT
            Input samples.

        Returns
        -------

        ArraySignalBatch
            Logits for each input sample.
        """
        ...


class LossGradientModelWrapper(Protocol[BatchT_contra]):
    """Protocol for loss gradient model wrappers."""

    def get_loss_gradient_wrt_last_layer(self, batch: BatchT_contra) -> ArraySignalBatch:
        """Compute the gradient of the loss w.r.t. the last layer for each sample in the batch.

        Parameters
        ----------

        batch : BatchT
            Input samples.

        Returns
        -------

        ArraySignalBatch
            Loss gradient for each input sample.
        """
        ...


class EmbeddingsModelWrapper(Protocol[BatchT_contra]):
    """Protocol for embeddings model wrappers."""

    def get_embeddings(self, batch: BatchT_contra) -> ArraySignalBatch:
        """Compute embeddings for each token of each sample in the batch.

        Parameters
        ----------

        batch : BatchT
            Input samples.

        Returns
        -------

        ArraySignalBatch
            Embeddings for each input sample.
        """
        ...


## ---------------------------------------------------------
## Single method ModelWrapper Protocols - Modality Specific
## ---------------------------------------------------------


class ActualCausalLogProbsWrapper(Protocol[BatchT_contra]):
    """Protocol for actual token log probabilities model wrappers."""

    def get_causal_logprobs(self, batch: BatchT_contra) -> RaggedArraySignalBatch:
        """Compute the log probability of each token in a sequence given its previous context, for each sequence in the
        batch.

        Parameters
        ----------

        batch : BatchT
            Input samples.

        Returns
        -------

        RaggedArraySignalBatch
            Causal probabilities for each input sample.
        """
        ...


class CausalLogitsModelWrapper(Protocol[BatchT_contra]):
    """Protocol for causal logits model wrappers."""

    def get_causal_logits(self, batch: BatchT_contra) -> RaggedArraySignalBatch:
        """Compute the logits of each token in a sequence given its previous context, for each sequence in the
        batch.

        Parameters
        ----------

        batch : BatchT
            Input samples.

        Returns
        -------

        RaggedArraySignalBatch
            Causal logits for each input sample.
        """
        ...


## ---------------------------------------------------------
## Combined method ModelWrapper Protocols (used for multi-requirements)
## ---------------------------------------------------------

## Classifiers


class LogitsAndTrueLabelModelWrapper(
    LogitsModelWrapper[BatchT_contra],
    TrueLabelModelWrapper[BatchT_contra],
    Protocol[BatchT_contra],
):
    """Protocol for models providing access to both logits and ground truth labels."""


class TrueAndPredictedLabelModelWrapper(
    TrueLabelModelWrapper[BatchT_contra],
    PredictedLabelModelWrapper[BatchT_contra],
    Protocol[BatchT_contra],
):
    """Protocol for models providing access to both predicted labels and ground truth labels."""


## LLMs


class ActualCausalLogProbsAndLossModelWrapper(
    ActualCausalLogProbsWrapper[BatchT_contra],
    LossModelWrapper[BatchT_contra],
    Protocol[BatchT_contra],
):
    """Protocol for models providing access to both actual tokens logprobabilities and loss."""


class TextGenerationWrapper(Protocol):

    def generate_text(
        self,
        batch: TextBatch | None,  # TODO should be TextBatch here maybe ?
        num_samples: int,
        max_new_tokens: int,
        initial_temp: float,
        final_temp: float | None,
        top_k: int,
        top_p: float = 1.0,
        min_p: float = 0.0,
        typical_p: float = 1.0,
        repetition_penalty: float = 1.0,
    ) -> list[TextBatch]:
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
        top_p : float, default=1.0
            Nucleus (top-p) filtering probability.
        min_p : float, default=0.0
            Minimum probability threshold (min-p sampling).
        typical_p : float, default=1.0
            Typical acceptance probability (typical sampling).
        repetition_penalty : float, default=1.0
            Penalty for repeating tokens.

        Returns
        -------
        generated_texts : list[str]
            The generated text continuations (excluding the provided prefixes).
        """
        ...
