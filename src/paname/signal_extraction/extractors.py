# SPDX-FileCopyrightText: 2026 PANAME Consortium (ANSSI, CNIL, Inria and PEReN)
#
# SPDX-License-Identifier: MIT

"""
SignalExtractor aims at abstracting away signal extraction for inference techniques.
SignalExtractor handle the typing of signals to extract from pair model+batch.
Formatting is delegated in signal_utils.py.
"""

from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Generic

import numpy as np

from paname.signal_extraction.model_wrappers.base import (
    ActualCausalLogProbsWrapper,
    AllParametersGradientModelWrapper,
    AllParametersGradientReconstructionErrorModelWrapper,
    EmbeddingsModelWrapper,
    FinishReasons,
    InputShapeModelWrapper,
    LogitsAndTrueLabelModelWrapper,
    LogitsModelWrapper,
    LossGradientModelWrapper,
    LossModelWrapper,
    MaskedLMEnergyModelWrapper,
    ParameterModelWrapper,
    PredictedLabelModelWrapper,
    TextGenerationWrapper,
    TopKCausalLogProbsWrapper,
    TrueLabelModelWrapper,
)
from paname.signal_extraction.model_wrappers.text_sampling import DEFAULT_TEXT_SAMPLING, TextSamplingParameters
from paname.typing import (
    ArraySignalBatch,
    BatchT,
    LabelSignalBatch,
    ModelWrapperT,
    RaggedArraySignalBatch,
    ScalarSignalBatch,
    SignalBatch,
    TextBatch,
    TopKLogProbsSignalBatch,
)


class SignalExtractor(ABC, Generic[BatchT, ModelWrapperT]):
    """Encapsulates how to extract and format signals from a pair model+batch.
    Extraction techniques leverage SignalExtractor to be as agnostic as possible to the pair model+batch.
    """

    @abstractmethod
    def extract(self, model_wrapper: ModelWrapperT, batch: BatchT) -> SignalBatch:
        """
        Extracts the signal for a single batch.

        Parameters
        ----------
        model_wrapper:ModelWrapperT
            Wrapped model.
        batch : BatchT
            Data batch.

        Returns
        -------
        SignalBatch
            Signal on the form of a np.ndarray of shape (batch_size, D)
        """
        ...


class ModelOnlySignalExtractor(ABC, Generic[ModelWrapperT]):
    """Encapsulates how to extract and format signals from a model."""

    @abstractmethod
    def extract(self, model_wrapper: ModelWrapperT) -> SignalBatch:
        """
        Extracts the signal.

        Parameters
        ----------
        model_wrapper : ModelWrapperT
            Wrapped model.

        Returns
        -------
        SignalBatch
            Signal (np.ndarray).
        """
        ...


class TrueLabelExtractor(SignalExtractor[BatchT, TrueLabelModelWrapper]):
    """Extracts the true (ground-truth) labels of the samples in a batch."""

    def extract(self, model_wrapper: TrueLabelModelWrapper[BatchT], batch: BatchT) -> LabelSignalBatch:
        """Return the true labels of the batch via ``get_true_labels``.

        Parameters
        ----------
        model_wrapper : TrueLabelModelWrapper[BatchT]
            Wrapper exposing the ground-truth labels.
        batch : BatchT
            The data batch.

        Returns
        -------
        LabelSignalBatch
            One true label per sample. Shape ``(batch_size,)``.
        """
        return model_wrapper.get_true_labels(batch)


class PredictedLabelExtractor(SignalExtractor[BatchT, PredictedLabelModelWrapper]):
    """Extracts the model's predicted labels of the samples in a batch."""

    def extract(self, model_wrapper: PredictedLabelModelWrapper[BatchT], batch: BatchT) -> LabelSignalBatch:
        """Return the model's predicted labels of the batch via ``get_predicted_labels``.

        Parameters
        ----------
        model_wrapper : PredictedLabelModelWrapper[BatchT]
            Wrapper exposing the predicted labels.
        batch : BatchT
            The data batch.

        Returns
        -------
        LabelSignalBatch
            One predicted label per sample. Shape ``(batch_size,)``.
        """
        return model_wrapper.get_predicted_labels(batch)


class LossExtractor(SignalExtractor[BatchT, LossModelWrapper]):
    """Extracts the model's per-sample loss."""

    def extract(self, model_wrapper: LossModelWrapper[BatchT], batch: BatchT) -> ScalarSignalBatch:
        """Return the model's loss on the batch via ``get_loss``.

        Parameters
        ----------
        model_wrapper : LossModelWrapper[BatchT]
            Wrapper exposing the per-sample loss.
        batch : BatchT
            The data batch.

        Returns
        -------
        ScalarSignalBatch
            One loss value per sample. Shape ``(batch_size,)``.
        """
        return model_wrapper.get_loss(batch)


class LogitsExtractor(SignalExtractor[BatchT, LogitsModelWrapper]):
    """Extracts the model's raw logits."""

    def extract(self, model_wrapper: LogitsModelWrapper[BatchT], batch: BatchT) -> ArraySignalBatch:
        """Return the model's raw logits on the batch via ``get_logits``.

        Parameters
        ----------
        model_wrapper : LogitsModelWrapper[BatchT]
            Wrapper exposing the raw logits.
        batch : BatchT
            The data batch.

        Returns
        -------
        ArraySignalBatch
            One logits vector per sample. Shape ``(batch_size, n_classes)``.
        """
        return model_wrapper.get_logits(batch)


class ActualCausalLogProbsExtractor(SignalExtractor[TextBatch, ActualCausalLogProbsWrapper]):
    """Extracts per-token causal (next-token) log-probabilities for each sequence in the batch.
    The result is ragged: one 1D array per sequence, as sequences have different lengths."""

    def extract(
        self, model_wrapper: ActualCausalLogProbsWrapper[TextBatch], batch: TextBatch
    ) -> RaggedArraySignalBatch:
        """Return the per-token causal log-probabilities of each sequence in the batch.

        Parameters
        ----------
        model_wrapper : ActualCausalLogProbsWrapper[TextBatch]
            Wrapper exposing the causal (next-token) log-probabilities.
        batch : TextBatch
            The text batch.

        Returns
        -------
        RaggedArraySignalBatch
            One 1D log-probability array per sequence (ragged, as sequences differ in length).
        """
        return model_wrapper.get_causal_logprobs(batch)


class TopKCausalLogProbsExtractor(SignalExtractor[TextBatch, TopKCausalLogProbsWrapper]):
    """Extracts the top-k next-token log-probabilities at each position of each sequence in the batch.
    The result is ragged: one (token_ids, logprobs) pair per sequence, as sequences have different lengths."""

    def extract(
        self,
        model_wrapper: TopKCausalLogProbsWrapper[TextBatch],
        batch: TextBatch,
        sampling_parameters: TextSamplingParameters = DEFAULT_TEXT_SAMPLING,
    ) -> TopKLogProbsSignalBatch:
        """Return the top-k next-token log-probabilities at each position of each sequence.

        Parameters
        ----------
        model_wrapper : TopKCausalLogProbsWrapper[TextBatch]
            Wrapper exposing the top-k causal log-probabilities.
        batch : TextBatch
            The text batch.
        sampling_parameters : TextSamplingParameters, default=DEFAULT_TEXT_SAMPLING
            Sampling settings forwarded to the wrapper (e.g. the ``top_k`` value).

        Returns
        -------
        TopKLogProbsSignalBatch
            One ``(token_ids, logprobs)`` pair per sequence (ragged, as sequences differ in
            length).
        """
        return model_wrapper.get_causal_logprobs_topk(batch, sampling_parameters=sampling_parameters)


class LastLayerGradientExtractor(SignalExtractor[BatchT, LossGradientModelWrapper]):
    """Extracts the gradient of the loss with respect to the model's last layer."""

    def extract(self, model_wrapper: LossGradientModelWrapper[BatchT], batch: BatchT) -> ArraySignalBatch:
        """Return the loss gradient w.r.t. the last layer via ``get_loss_gradient_wrt_last_layer``.

        Parameters
        ----------
        model_wrapper : LossGradientModelWrapper[BatchT]
            Wrapper exposing the last-layer gradient.
        batch : BatchT
            The data batch.

        Returns
        -------
        ArraySignalBatch
            One gradient per sample, flattened over the last layer.
            Shape ``(batch_size, out_classes * in_features)``.
        """
        # Raw last layer gradient shape: (batch_size, out_classes, in_features_last_layer)
        return model_wrapper.get_loss_gradient_wrt_last_layer(batch)


class AllParametersGradientExtractor(SignalExtractor[BatchT, AllParametersGradientModelWrapper]):
    """Extracts the gradient of the loss with respect to all model parameters."""

    def extract(self, model_wrapper: AllParametersGradientModelWrapper[BatchT], batch: BatchT) -> ArraySignalBatch:
        """Return the loss gradient w.r.t. all parameters via ``get_loss_gradient_wrt_all_params``.

        Parameters
        ----------
        model_wrapper : AllParametersGradientModelWrapper[BatchT]
            Wrapper exposing the full-parameter gradient.
        batch : BatchT
            The data batch.

        Returns
        -------
        ArraySignalBatch
            One gradient per sample, flattened over all parameters.
        """
        return model_wrapper.get_loss_gradient_wrt_all_params(batch)


class AllParametersGradientReconstructionErrorExtractor(
    SignalExtractor[BatchT, AllParametersGradientReconstructionErrorModelWrapper]
):
    """Extracts the gradient-reconstruction error of the loss w.r.t. all parameters."""

    def extract(  # type: ignore
        self,
        model_wrapper: AllParametersGradientReconstructionErrorModelWrapper[BatchT],
        batch: BatchT,
        target_gradients: BatchT,
        reconstruction_loss: Callable,
        return_gradients: bool = False,
    ) -> float | tuple[float, ArraySignalBatch]:
        """Return the reconstruction error of the target gradients, and optionally the gradients.

        The wrapper measures how well its reconstructed gradients match ``target_gradients`` on
        ``batch`` using ``reconstruction_loss``; when ``return_gradients`` is set, the
        (reconstructed) gradients are returned alongside the scalar error.

        Parameters
        ----------
        model_wrapper : AllParametersGradientReconstructionErrorModelWrapper[BatchT]
            Wrapper exposing the gradient reconstruction error.
        batch : BatchT
            The data batch.
        target_gradients : BatchT
            The reference gradients the reconstruction is compared against.
        reconstruction_loss : Callable
            Loss function used to measure the reconstruction error.
        return_gradients : bool, default=False
            If ``True``, also return the gradients, not just the scalar error.

        Returns
        -------
        float | tuple[float, ArraySignalBatch]
            The scalar reconstruction error, or ``(error, gradients)`` when
            ``return_gradients`` is ``True``.
        """
        return model_wrapper.get_loss_gradient_reconstruction_error(
            batch, target_gradients, reconstruction_loss, return_gradients=return_gradients
        )


class ParameterExtractor(ModelOnlySignalExtractor[ParameterModelWrapper]):
    """Extracts the raw parameters of a model (no batch is involved)."""

    def extract(self, model_wrapper: ParameterModelWrapper) -> ArraySignalBatch:
        """Return the model's parameters via ``get_parameters``.

        Parameters
        ----------
        model_wrapper : ParameterModelWrapper
            Wrapper exposing the model parameters.

        Returns
        -------
        ArraySignalBatch
            The model parameters, flattened into a single array.
        """
        return model_wrapper.get_parameters()


class InputShapeExtractor(SignalExtractor[BatchT, InputShapeModelWrapper]):
    """Extracts the shape of each input sample in a batch."""

    def extract(  # type: ignore
        self, model_wrapper: InputShapeModelWrapper[BatchT], batch: BatchT
    ) -> tuple[int, ...]:
        """Return the shape of the input samples in the batch via ``get_input_shape``.

        Parameters
        ----------
        model_wrapper : InputShapeModelWrapper[BatchT]
            Wrapper exposing the input shape.
        batch : BatchT
            The data batch.

        Returns
        -------
        tuple[int, ...]
            The shape of the input samples.
        """
        return model_wrapper.get_input_shape(batch)


class EmbeddingsExtractor(SignalExtractor[BatchT, EmbeddingsModelWrapper]):
    """Extracts the model's embeddings."""

    def extract(self, model_wrapper: EmbeddingsModelWrapper[BatchT], batch: BatchT) -> ArraySignalBatch:
        """Return the model's embeddings on the batch via ``get_embeddings``.

        Parameters
        ----------
        model_wrapper : EmbeddingsModelWrapper[BatchT]
            Wrapper exposing the embeddings.
        batch : BatchT
            The data batch.

        Returns
        -------
        ArraySignalBatch
            One embedding vector per sample.
        """
        return model_wrapper.get_embeddings(batch)


class TextGenerationExtractor(SignalExtractor[TextBatch, TextGenerationWrapper]):
    """Generates text candidates with a language-model wrapper."""

    def extract(  # type: ignore
        self,
        model_wrapper: TextGenerationWrapper,
        batch: TextBatch | None = None,
        sampling_parameters: TextSamplingParameters = DEFAULT_TEXT_SAMPLING,
    ) -> tuple[list[TextBatch], list[FinishReasons]]:
        """Generate text continuations for the batch (or unconditionally).

        Parameters
        ----------
        model_wrapper : TextGenerationWrapper
            Wrapper exposing ``generate_text``.
        batch : TextBatch | None, default=None
            The prompt batch to condition generation on. When ``None``, generation is
            unconditional.
        sampling_parameters : TextSamplingParameters, default=DEFAULT_TEXT_SAMPLING
            Sampling settings forwarded to the wrapper.

        Returns
        -------
        tuple[list[TextBatch], list[FinishReasons]]
            The generated text batches and their corresponding finish reasons.
        """
        model_wrapper.check_sampling_parameters(sampling_parameters)
        return model_wrapper.generate_text(batch=batch, sampling_parameters=sampling_parameters)


class MaskedLMEnergyExtractor(SignalExtractor[TextBatch, MaskedLMEnergyModelWrapper]):
    """Extracts a masked-language-model energy signal for each sequence in a batch."""

    def __init__(self, n_masks: int = 10, mask_ratio: float = 0.15, seed: int = 0):
        self.n_masks = n_masks
        self.mask_ratio = mask_ratio
        self.seed = seed

    def extract(self, model_wrapper: MaskedLMEnergyModelWrapper[TextBatch], batch: TextBatch) -> ScalarSignalBatch:
        """Return the masked-LM energy of the batch via ``get_masked_lm_energy``.

        The energy is computed with the ``n_masks`` / ``mask_ratio`` / ``seed`` configured at
        construction time.

        Parameters
        ----------
        model_wrapper : MaskedLMEnergyModelWrapper[TextBatch]
            Wrapper exposing the masked-LM energy.
        batch : TextBatch
            The text batch.

        Returns
        -------
        ScalarSignalBatch
            One energy value per sample. Shape ``(batch_size,)``.
        """
        return model_wrapper.get_masked_lm_energy(
            batch, n_masks=self.n_masks, mask_ratio=self.mask_ratio, seed=self.seed
        )


## ---------------------------------------------------------
## Combined Signals
## ---------------------------------------------------------


class TrueClassLogitExtractor(SignalExtractor[BatchT, LogitsAndTrueLabelModelWrapper]):
    """Extracts the logits corresponding to the true labels.
    Used for both RMIA & LiRA."""

    def extract(self, model_wrapper: LogitsAndTrueLabelModelWrapper[BatchT], batch: BatchT) -> ScalarSignalBatch:
        """Return the logit of the true class for each sample in the batch.

        Parameters
        ----------
        model_wrapper : LogitsAndTrueLabelModelWrapper[BatchT]
            Wrapper exposing both the logits and the true labels.
        batch : BatchT
            The data batch.

        Returns
        -------
        ScalarSignalBatch
            One true-class logit per sample. Shape ``(batch_size,)``.
        """

        logits = model_wrapper.get_logits(batch)  # (batch_size, n_classes)
        labels = model_wrapper.get_true_labels(batch)  # (batch_size,)

        batch_indices = np.arange(len(logits))
        true_class_logits = logits[batch_indices, labels]

        return true_class_logits
