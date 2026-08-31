# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Protocols for signal extraction capabilities from wrapped models."""
# pylint: disable=redundant-returns-doc
# pylint doesn't handle well protocols so mandatory to disable ellipsis checks and redudants docs

from collections.abc import Sequence
from typing import Protocol

from paname.typing import ArraySignalBatch, BatchT_contra, LabelSignalBatch, RaggedArraySignalBatch, ScalarSignalBatch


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
    """Protocol for actual token log probabilities model wrappers.

    Besides the batch-level causal log-probabilities, implementers expose
    tokenization and token-ID-level causal log probabilities. These are the
    interface used by the discoverable extraction evaluation, which scores
    suffixes under greedy, top-k, and top-p sampling policies: the first two
    from the per-position top-k candidates, and top-p from the
    full-vocabulary distribution, which only backends exposing
    ``get_full_causal_logprobs`` can support.
    """

    def get_causal_logprobs(
        self,
        batch: BatchT_contra,
        temperature: float = 1.0,
        top_k: int | None = None,
        top_p: float | None = None,
    ) -> RaggedArraySignalBatch:
        """Compute the log probability of each token in a sequence given its previous context, for each sequence in the
        batch.

        With the default parameters this is the plain greedy signal: the log
        probability of each token under the unmodified model distribution.
        When a sampling policy is requested, the per-position distribution is
        first tempered by ``temperature``, truncated by top-k or nucleus
        (``top_p``), and renormalized, and the log probability is computed
        within that distribution.

        Parameters
        ----------

        batch : BatchT
            Input samples. For text-based wrappers, the ``text`` column may
            hold either strings or pre-tokenized token ID sequences.
        temperature : float, default=1.0
            Strictly positive temperature applied to the per-position
            distribution.
        top_k : int or None, default=None
            If set, keep only the ``top_k`` highest-log-probability tokens at
            each position and renormalize the distribution over them.
            Mutually exclusive with ``top_p``.
        top_p : float or None, default=None
            If set, keep the nucleus of tokens whose cumulative probability
            reaches ``top_p`` at each position and renormalize the
            distribution over them. Mutually exclusive with ``top_k``.

        Returns
        -------

        RaggedArraySignalBatch
            Causal probabilities for each input sample.
        """
        ...

    def tokenize_ids(self, texts: Sequence[str], add_special_tokens: bool = True) -> list[list[int]]:
        """Tokenize a batch of texts with the model tokenizer.

        Parameters
        ----------

        texts : Sequence[str]
            Texts to tokenize.
        add_special_tokens : bool, default=True
            Whether to include the tokenizer special tokens.

        Returns
        -------

        list[list[int]]
            Token IDs of each text.
        """
        ...

    def get_causal_top_logprobs(
        self, token_ids: Sequence[Sequence[int]], top_k: int = 1
    ) -> list[list[tuple[float | None, dict[str, float]]]]:
        """Compute the log probability of each token in a batch of sequences given its previous context, along
        with the top-k candidate tokens at each position.

        Parameters
        ----------

        token_ids : Sequence[Sequence[int]]
            Token ID sequences to score.
        top_k : int, default=1
            Number of highest-log-probability candidate tokens returned at each position.

        Returns
        -------

        list[list[tuple[float | None, dict[str, float]]]]
            One per-sequence result per input sequence, each with one
            ``(token_logprob, top_logprobs)`` entry per position: the log-probability of the actual token
            (``None`` for the first position, which is not conditioned on any previous token) and a mapping of
            up to ``top_k`` candidate tokens to their log-probabilities, sorted by decreasing log-probability
            (empty for the first position).
        """
        ...

    def get_full_causal_logprobs(self, token_ids: Sequence[Sequence[int]]) -> list[list[ArraySignalBatch | None]]:
        """Compute the log probability of every vocabulary token at each position of a batch of sequences.

        Parameters
        ----------

        token_ids : Sequence[Sequence[int]]
            Token ID sequences to score.

        Returns
        -------

        list[list[ArraySignalBatch or None]]
            One per-sequence result per input sequence, each with one
            full-vocabulary log-probability vector per position. The first entry is ``None`` because the
            first token is not conditioned on any previous token.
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


class TextGenerationWrapper(Protocol[BatchT_contra]):

    def generate_text(
        self,
        batch: BatchT_contra | None,
        num_samples: int,
        max_new_tokens: int,
        initial_temp: float,
        final_temp: float | None,
        top_k: int,
    ) -> list[str]:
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
        generated_texts : list[str]
            The generated text continuations (excluding the provided prefixes).
        """
        ...
