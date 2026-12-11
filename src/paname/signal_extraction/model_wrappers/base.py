# SPDX-FileCopyrightText: 2026 PANAME Consortium (ANSSI, CNIL, Inria and PEReN)
#
# SPDX-License-Identifier: MIT

"""Protocols for signal extraction capabilities from wrapped models."""
# pylint: disable=redundant-returns-doc
# pylint doesn't handle well protocols so mandatory to disable ellipsis checks and redudants docs

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from enum import Enum
from typing import Generic, Protocol, Self, TypeVar

from paname.signal_extraction.model_wrappers.text_sampling import (
    DEFAULT_TEXT_SAMPLING as DEFAULT_TEXT_SAMPLING,
)
from paname.signal_extraction.model_wrappers.text_sampling import (
    MIN_DECAY_TEMPERATURE as MIN_DECAY_TEMPERATURE,
)
from paname.signal_extraction.model_wrappers.text_sampling import (
    TextSamplingParameters as TextSamplingParameters,
)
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


LocalModelT = TypeVar("LocalModelT")
WrappedModelT = TypeVar("WrappedModelT", bound="ModelWrapperBase")


class EvaluableModelWrapper(Protocol):
    """Protocol for model wrappers that expose an ``eval()`` lifecycle context.

    ``eval()`` yields the wrapped model (typed as ``Self``) so callers keep full
    static knowledge of the wrapped model's capabilities inside a
    ``with ... eval() as model:`` block. Every capability Protocol and
    :class:`~.ModelWrapperBase` implement it.
    """

    @contextmanager
    def eval(self) -> Iterator[Self]: ...


class ModelWrapperBase(EvaluableModelWrapper):
    """Base class for concrete model wrappers exposing an ``eval()`` lifecycle.

    ``eval()`` yields the wrapper itself by default (so extraction code can run
    its ``get_*`` methods off the returned wrapper). Wrappers that defer
    materializing the underlying model (e.g. :class:`LazyLoadModelWrapper`)
    override the pre/post hooks to load and release it around the ``eval()``
    block.
    """

    def pre_evaluation(self) -> "Self":
        """Hook run before entering the ``eval()`` block.

        Returns the model wrapper extraction code should use inside the block.
        The default returns ``self``.
        """
        return self

    def post_evaluation(self, model_wrapper: "ModelWrapperBase") -> None:
        """Hook run when leaving the ``eval()`` block, receiving the wrapper returned
        by :meth:`pre_evaluation`. The default is a no-op.
        """

    @contextmanager
    def eval(self) -> Iterator[Self]:
        """Enter the evaluation lifecycle of the wrapped model.

        Extraction code should call the model's signal-extraction methods inside a
        ``with wrapper.eval() as model:`` block so lazily-loaded wrappers
        materialize their underlying model exactly when it is needed.
        """
        model_wrapper = self.pre_evaluation()
        try:
            yield model_wrapper
        finally:
            self.post_evaluation(model_wrapper)


class LazyLoadModelWrapper(ModelWrapperBase, Generic[LocalModelT, WrappedModelT]):
    """A model wrapper that materializes its underlying model on demand.

    The raw model is loaded (via ``model_loader``) and wrapped (via
    ``model_wrapper``) the first time it is needed inside an ``eval()`` block, and
    released once the reference count returns to zero.
    """

    def __init__(
        self,
        model_loader: Callable[[], LocalModelT],
        model_wrapper: Callable[[LocalModelT], WrappedModelT],
    ) -> None:
        self._model_loader = model_loader
        self._model_wrapper_factory = model_wrapper
        self._model: WrappedModelT | None = None
        self._refcount: int = 0

    def pre_evaluation(self) -> WrappedModelT:
        self._refcount += 1
        if self._model is None:
            self._model = self._model_wrapper_factory(self._model_loader())
        return self._model

    @contextmanager
    def eval(self) -> Iterator[WrappedModelT]:
        """Enter the evaluation lifecycle, yielding the materialized underlying model."""
        model_wrapper = self.pre_evaluation()
        try:
            yield model_wrapper
        finally:
            self.post_evaluation(model_wrapper)

    def post_evaluation(self, model_wrapper: "ModelWrapperBase") -> None:
        self._refcount -= 1
        if self._refcount == 0:
            self._model = None


## ---------------------------------------------------------
## Single method ModelWrapper Protocols
## ---------------------------------------------------------


class TrueLabelModelWrapper(EvaluableModelWrapper, Protocol[BatchT_contra]):
    """Protocol for model wrappers that can return the ground-truth labels of a batch."""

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


class PredictedLabelModelWrapper(EvaluableModelWrapper, Protocol[BatchT_contra]):
    """Protocol for model wrappers that can return the predicted labels of a batch."""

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


class LossModelWrapper(EvaluableModelWrapper, Protocol[BatchT_contra]):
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


class LogitsModelWrapper(EvaluableModelWrapper, Protocol[BatchT_contra]):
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


class LossGradientModelWrapper(EvaluableModelWrapper, Protocol[BatchT_contra]):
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


class AllParametersGradientModelWrapper(EvaluableModelWrapper, Protocol[BatchT_contra]):
    """Protocol for model wrappers that compute the loss gradient w.r.t. all parameters."""

    def get_loss_gradient_wrt_all_params(self, batch: BatchT_contra) -> ArraySignalBatch:
        """
        Compute the gradient of the loss w.r.t. all model parameters for each sample in the batch.

        Parameters
        ----------

        batch : BatchT
            Input samples.

        Returns
        -------

        batch_loss_gradient : ArraySignalBatch
            Concatenated loss gradients for each input sample.
        """
        ...


class AllParametersGradientReconstructionErrorModelWrapper(EvaluableModelWrapper, Protocol[BatchT_contra]):
    """Protocol for wrappers exposing the gradient-reconstruction error w.r.t. all parameters."""

    def get_loss_gradient_reconstruction_error(
        self,
        batch: BatchT_contra,
        target_gradients: BatchT_contra,
        reconstruction_loss: Callable,
        return_gradients: bool,
    ) -> float | tuple[float, ArraySignalBatch]:
        """
        Compute the specified reconstruction error function for the gradient of the loss w.r.t. all
        parameters.
        Optionally returns the gradient of this function w.r.t. input data.

        Parameters
        ----------

        batch : BatchT
            Input samples.
        target_gradients : BatchT
            Gradient of the loss w.r.t. all parameters for the true input samples.
        reconstruction_loss : Callable
            Loss function for the predicted gradients.
        return_gradients : bool
            If True, the gradient of the reconstruction error w.r.t. the input samples is returned.

        Returns
        -------

        reconstruction_error : float
            Total difference between the computed gradients and the provided targets according
            to the provided error function.
        reconstruction_error_gradient : ArraySignalBatch (optional)
            Gradient of the reconstruction error w.r.t. the input samples.
        """
        ...


class EmbeddingsModelWrapper(EvaluableModelWrapper, Protocol[BatchT_contra]):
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


class ParameterModelWrapper(EvaluableModelWrapper, Protocol):
    """Protocol for model wrappers that can access model parameters."""

    def get_parameters(self) -> ArraySignalBatch:
        """Returns all model parameters as a 1D array.

        Returns
        -------

        parameters : ArraySignalBatch
            Model parameters.
        """
        ...


class InputShapeModelWrapper(EvaluableModelWrapper, Protocol[BatchT_contra]):
    """Protocol for model wrappers that can report the shape of their input samples."""

    def get_input_shape(self, batch: BatchT_contra) -> tuple[int, ...]:
        """Returns the shape of each input sample in a batch.

        Parameters
        ----------
        batch : BatchT
            Input samples.

        Returns
        -------

        sample_shape : tuple[int, ...]
            Shape of each input sample (e.g. (3, 64, 64) for an RGB image).
        """
        ...


## ---------------------------------------------------------
## Single method ModelWrapper Protocols - Modality Specific
## ---------------------------------------------------------


class ActualCausalLogProbsWrapper(EvaluableModelWrapper, Protocol[BatchT_contra]):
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


class TopKCausalLogProbsWrapper(EvaluableModelWrapper, Protocol[BatchT_contra]):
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


class CausalLogitsModelWrapper(EvaluableModelWrapper, Protocol[BatchT_contra]):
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


class MaskedLMEnergyModelWrapper(EvaluableModelWrapper, Protocol[BatchT_contra]):
    """Protocol for masked language model energy wrappers."""

    def get_masked_lm_energy(
        self, batch: BatchT_contra, n_masks: int = 10, mask_ratio: float = 0.15, seed: int = 0
    ) -> ScalarSignalBatch:
        r"""Compute the energy of each sequence in the batch under a masked language model.

        .. math::
           E(s; \theta) = -\frac{1}{K} \sum_{k=1}^{K} \sum_{i \in I_k} \log p(s_i \mid s_{\setminus I_k}; \theta)

        Each pattern masks :math:`\lceil r \times n \rceil` tokens, where :math:`r` is
        ``mask_ratio`` and :math:`n` is the number of tokens of the sequence that are neither padding nor
        special tokens; padding and special tokens are never masked. The patterns of a
        sequence only depend on its tokens and on ``seed``, not on the rest of the batch.

        Parameters
        ----------

        batch : BatchT
            Input samples.
        n_masks : int, default=10
            Number :math:`K` of random masking patterns the energy is averaged over.
        mask_ratio : float, default=0.15
            Fraction of the tokens of a sequence masked in each pattern, in :math:`]0, 1]`.
        seed : int, default=0
            Seed of the masking patterns. Same seed and same inputs give the same energy.

        Returns
        -------

        ScalarSignalBatch
            Energy of each input sample, shape ``(batch_size,)``. Lower is more likely
            under the model.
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


class WhiteBoxPredictionModelWrapper(
    ParameterModelWrapper,
    AllParametersGradientModelWrapper,
    AllParametersGradientReconstructionErrorModelWrapper,
):
    """Protocol for models providing full access to their parameters and gradients."""


class InformedAdversaryModelWrapper(
    ParameterModelWrapper,
    AllParametersGradientModelWrapper[BatchT_contra],
    AllParametersGradientReconstructionErrorModelWrapper[BatchT_contra],
    TrueLabelModelWrapper[BatchT_contra],
    InputShapeModelWrapper[BatchT_contra],
    Protocol[BatchT_contra],
):
    """Protocol for models supporting the informed adversary reconstruction attack.

    Combines the white-box capabilities of :class:`WhiteBoxPredictionModelWrapper`
    (parameters, gradients, gradient reconstruction error) with access to the true
    labels and to the per-sample input dimensions, all required by
    :class:`~paname.extraction_techniques.reconstruction.informed_adversary.InformedAdversaryReconstruction`.
    """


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


class TextGenerationWrapper(EvaluableModelWrapper, Protocol):
    """Protocol for model wrappers that can generate text, conditionally or unconditionally."""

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

        Note that :class:`~paname.extraction_techniques.reconstruction.LLMFromSamplingReconstruction`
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


class ImageGenerationWrapper(EvaluableModelWrapper, Protocol[BatchT_contra, ImageBatchT]):
    """Protocol for model wrappers that can generate images, from text or unconditionally."""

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
