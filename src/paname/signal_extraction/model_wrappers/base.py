# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Protocols for signal extraction capabilities from wrapped models."""
# pylint: disable=redundant-returns-doc
# pylint doesn't handle well protocols so mandatory to disable ellipsis checks and redudants docs

from dataclasses import dataclass
from enum import Enum
from typing import Protocol

from paname.typing import (
    ArraySignalBatch,
    BatchT_contra,
    ImageBatchT,
    LabelSignalBatch,
    RaggedArraySignalBatch,
    ScalarSignalBatch,
    TextBatch,
    TopKLogProbsSignalBatch,
)


#: Lowest temperature for decaying schedule
MIN_DECAY_TEMPERATURE = 1e-2


@dataclass(frozen=True)
class TextSamplingParameters:
    """Backend-agnostic generation config parameters.

    Parameters
    ----------
    num_samples : int, default=1
        Number of continuations per input text. Must be 1 under greedy decoding.
    max_new_tokens : int, default=50
        Maximum number of tokens to generate per continuation.
    initial_temp : float, default=1.0
        Sampling temperature at the first generated token. 0 means greedy decoding.
    final_temp : float | None, default=None
        Temperature at the last generated token. If None, the temperature stays
        constant at ``initial_temp``; otherwise it decays linearly between the two.
        Under a decaying schedule it must be 0 (read as "decay to near-greedy") or at
        least ``MIN_DECAY_TEMPERATURE``, since the decay is clamped to that value.
    top_k : int, default=40
        Top-K truncation applied when sampling. Set to 0 to disable. When passed to
        :meth:`TopKCausalLogProbsWrapper.get_causal_logprobs_topk`, it is the number
        of top tokens returned at each position and must be >= 1 (``0`` is rejected
        there, as the signal needs at least one token).
    top_p : float, default=1.0
        Nucleus (top-p) filtering probability. 1.0 disables it.
    min_p : float, default=0.0
        Minimum probability threshold (min-p sampling). 0.0 disables it.
    typical_p : float, default=1.0
        Typical acceptance probability (typical sampling). 1.0 disables it.
    repetition_penalty : float, default=1.0
        Penalty for repeating tokens. 1.0 disables it. Applied whether or not we
        sample, so backends must pin it rather than inherit their own default.
        Not comparable across backends: HF and vLLM penalise the whole context,
        llama.cpp only the last ``last_n_tokens_size`` tokens.
    seed : int | None, default=None
        Seed for the backend sampler. Reproducibility holds only *within* a backend:
        the same seed gives different text on HF, GGUF and vLLM.

    Raises
    ------
    ValueError
        If a temperature is negative, if a truncation or penalty param is out of range,
        if a decaying schedule is requested with ``initial_temp <= 0``, with
        top-p/min-p/typical-p, or towards a final temperature below the clamp, if
        ``num_samples < 1``, if ``max_new_tokens < 1``, or if ``num_samples > 1``
        under greedy decoding.
    """

    num_samples: int = 1
    max_new_tokens: int = 50
    initial_temp: float = 1.0
    final_temp: float | None = None
    top_k: int = 40
    top_p: float = 1.0
    min_p: float = 0.0
    typical_p: float = 1.0
    repetition_penalty: float = 1.0
    seed: int | None = None

    def __post_init__(self) -> None:
        # Are parameters in accepted range ?
        if self.initial_temp < 0 or self.resolved_final_temp < 0:
            raise ValueError("Both temperatures must be non-negative")
        if self.num_samples < 1:
            raise ValueError("num_samples must be >=1")
        if self.max_new_tokens < 1:
            raise ValueError(f"max_new_tokens must be >=1, got {self.max_new_tokens}.")

        # Are the truncation and penalty parameters in their accepted ranges ?
        if self.top_k < 0:
            raise ValueError(f"top_k must be >=0 (0 disables it), got {self.top_k}.")
        if not 0 < self.top_p <= 1:
            raise ValueError(f"top_p must be in (0, 1], got {self.top_p}.")
        if not 0 <= self.min_p <= 1:
            raise ValueError(f"min_p must be in [0, 1], got {self.min_p}.")
        if not 0 < self.typical_p <= 1:
            raise ValueError(f"typical_p must be in (0, 1], got {self.typical_p}.")
        if self.repetition_penalty <= 0:
            raise ValueError(f"repetition_penalty must be > 0, got {self.repetition_penalty}.")

        # Is decaying consistent with the temperatures ?
        if self.use_decaying_temp and self.initial_temp <= 0:
            raise ValueError(f"initial_temp must be > 0 when decaying temperature, got {self.initial_temp}.")

        # A decay target below the clamp would be silently rounded up to it. Exactly 0 is allowed and
        # documented as "decay to near-greedy", floored at MIN_DECAY_TEMPERATURE.
        if self.use_decaying_temp and 0 < self.resolved_final_temp < MIN_DECAY_TEMPERATURE:
            raise ValueError(
                f"final_temp must be 0 or >= {MIN_DECAY_TEMPERATURE} when decaying temperature "
                f"(the decay is clamped to {MIN_DECAY_TEMPERATURE}), got {self.resolved_final_temp}."
            )

        # Is decaying consistent with the probability mass parameters ?
        if self.use_decaying_temp and (self.top_p != 1.0 or self.min_p != 0.0 or self.typical_p != 1.0):
            raise ValueError(
                "Decaying temperature is only supported with top-k truncation; "
                "top_p/min_p/typical_p interact with the temperature schedule differently "
                "across backends."
            )

        # If deterministic, only sample once !
        if self.num_samples > 1 and not self.do_sample:
            raise ValueError(
                f"num_samples must be 1 for greedy decoding (initial_temp=final_temp=0), got {self.num_samples}."
            )

    @property
    def resolved_final_temp(self) -> float:
        """Final temperature, with ``None`` read as "hold ``initial_temp`` throughout"."""
        return self.initial_temp if self.final_temp is None else self.final_temp

    @property
    def use_decaying_temp(self) -> bool:
        """Whether the temperature decays over the generated tokens."""
        return self.initial_temp != self.resolved_final_temp

    @property
    def do_sample(self) -> bool:
        """Whether to sample at all, as opposed to greedy decoding."""
        return self.initial_temp > 0

    @property
    def backend_temperature(self) -> float:
        """Temperature for the backend specific sampler.

        Under a decaying schedule the backend samples at 1.0 and a logits processor
        applies the schedule itself, so the two must not both scale the logits.
        """
        if self.use_decaying_temp:
            return 1.0
        return self.initial_temp


DEFAULT_TEXT_SAMPLING = TextSamplingParameters()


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


class TopKCausalLogProbsWrapper(Protocol[BatchT_contra]):
    """Protocol for per-position top-k log probabilities model wrappers."""

    def get_causal_logprobs_topk(
        self, batch: BatchT_contra, sampling_parameters: TextSamplingParameters = DEFAULT_TEXT_SAMPLING
    ) -> TopKLogProbsSignalBatch:
        """Compute, at each position of each sequence in the batch, the top
        ``sampling_parameters.top_k`` most probable next tokens and their log
        probabilities.

        The causal shift semantics are identical to
        :meth:`ActualCausalLogProbsWrapper.get_causal_logprobs`: the entry at position
        *i* is the top-``top_k`` of P(token *i+1* | tokens 0..i), so a sequence of
        ``n_tokens`` yields ``n_tokens - 1`` positions. Unlike
        ``get_causal_logprobs``, the returned log probabilities are the full next-token
        distribution truncated to the top ``top_k``, not the log probability of the
        actually observed token.

        Parameters
        ----------

        batch : BatchT
            Input samples.
        sampling_parameters : TextSamplingParameters, default=DEFAULT_TEXT_SAMPLING
            The number of top tokens returned at each position is
            ``sampling_parameters.top_k``, which must be >= 1 (unlike sampling, where
            ``top_k=0`` disables the truncation).

        Returns
        -------

        TopKLogProbsSignalBatch
            One (token_ids, logprobs) pair per sequence, each array of shape
            ``(n_positions, top_k)``, sorted by descending logprob.

        Raises
        ------

        ValueError
            If ``sampling_parameters.top_k < 1``.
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


class FinishReasons(Enum):
    """Why a generated sequence stopped.

    One reason is reported per generated row.
    """

    finishes_because_of_eos = "eos"
    finishes_because_of_max_tokens = "max_tokens"


class TextGenerationWrapper(Protocol):
    def check_sampling_parameters(self, sampling_parameters: TextSamplingParameters) -> None:
        """Raise ``NotImplementedError`` if the backend is not consistent with parameters.

        Backends that support the full :class:`TextSamplingParameters` space must
        override this with an explicit no-op (``return None``)."""

        raise NotImplementedError(f"{type(self).__name__} must implement check_sampling_parameters().")

    def generate_text(
        self,
        batch: TextBatch | None = None,
        sampling_parameters: TextSamplingParameters = DEFAULT_TEXT_SAMPLING,
    ) -> tuple[list[TextBatch], list[FinishReasons]]:
        """
        Generates text either unconditionally (from BOS) or continuing from provided prefixes.

        Fixed-temperature sampling and greedy decoding are supported by every implementer.
        The rest is backend-dependent, an unsupported option raises
        ``NotImplementedError``.

        +--------------------------+---------+---------+----------------------+
        | Option                   | HF      | GGUF    | vLLM                 |
        +==========================+=========+=========+======================+
        | Decaying temperature     | yes     | yes     | ``NotImplemented``   |
        +--------------------------+---------+---------+----------------------+
        | ``typical_p``            | yes     | yes     | ``NotImplemented``   |
        +--------------------------+---------+---------+----------------------+
        | ``repetition_penalty``   | context | window  | context              |
        | scope                    |         |         |                      |
        +--------------------------+---------+---------+----------------------+

        Note that :class:`~paname.extraction_techniques.reconstruction.carlini2020.LLMReconstruction`
        defaults to a decaying schedule, so it cannot run on the vLLM wrapper as configured.

        Parameters
        ----------
        batch : TextBatch or None, default=None
            If provided, must contain a "text" key with a list of prefixes (prompts).
            If None, generates unconditionally using the model's BOS token.
        sampling_parameters : TextSamplingParameters or None, default=None
            How to sample, already validated. If None, the defaults of
            :class:`TextSamplingParameters` are used.

        Raises
        ------
        NotImplementedError
            If the backend does not support a requested option, cf table.

        Returns
        -------
        generated_texts : list[TextBatch]
            ``batch_size`` batches, one per input text. Batch ``i`` holds the
            ``num_samples`` continuations generated for input ``i`` (layout
            ``B x num_samples``, matching :class:`AbstractPerturbator.perturbate`).
            For unconditional generation there is a single batch.
        finish_reasons : list[FinishReasons]
            One reason per generated row, aligned in input-major then sample order:
            ``finish_reasons[i * num_samples + s]`` corresponds to
            ``generated_texts[i]["text"][s]``. ``finishes_because_of_eos`` when the
            sequence hit an EOS/stop token, ``finishes_because_of_max_tokens`` when it
            ran out of ``max_new_tokens``.
        """
        ...


class ImageGenerationWrapper(Protocol[BatchT_contra, ImageBatchT]):
    def generate_images(
        self,
        batch: BatchT_contra | None,
        num_samples: int,
        num_inference_steps: int,
        guidance_scale: float,
        height: int | None,
        width: int | None,
        seed: int | None,
    ) -> ImageBatchT:
        """
        Generates images from provided text prompts or unconditionally.

        Parameters
        ----------
        batch : BatchT or None, default=None
            If provided, must contain a "text" key with a list of prompts.
            If None, generates unconditionally (e.g., using a blank or default prompt).
        num_samples : int, default=1
            If batch is None, this is the total number of images to generate.
            If batch is provided, this is the number of images to generate *per prompt*.
        num_inference_steps : int, default=30
            The number of denoising steps used in the diffusion process.
        guidance_scale : float, default=7.0
            Classifier-free guidance scale. Higher values force the model to follow
            the prompt more strictly at the potential cost of image diversity.
        height : int | None, default=None
            The height of the generated image(s) in pixels. If None, uses the model's default.
        width : int | None, default=None
            The width of the generated image(s) in pixels. If None, uses the model's default.
        seed : int | None, default=None
            A random seed to ensure reproducibility of the generation process.

        Returns
        -------
        generated_images : ImageBatchT
            The generated images (e.g., a list of PIL Images, NumPy arrays, or PyTorch tensors).
        """
        ...
