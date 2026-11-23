# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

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
    Attacks leverage SignalExtractor to be as agnostic as possible to the pair model+batch.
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
    def extract(self, model_wrapper: TrueLabelModelWrapper[BatchT], batch: BatchT) -> LabelSignalBatch:
        return model_wrapper.get_true_labels(batch)


class PredictedLabelExtractor(SignalExtractor[BatchT, PredictedLabelModelWrapper]):
    def extract(self, model_wrapper: PredictedLabelModelWrapper[BatchT], batch: BatchT) -> LabelSignalBatch:
        return model_wrapper.get_predicted_labels(batch)


class LossExtractor(SignalExtractor[BatchT, LossModelWrapper]):
    def extract(self, model_wrapper: LossModelWrapper[BatchT], batch: BatchT) -> ScalarSignalBatch:
        return model_wrapper.get_loss(batch)


class LogitsExtractor(SignalExtractor[BatchT, LogitsModelWrapper]):
    def extract(self, model_wrapper: LogitsModelWrapper[BatchT], batch: BatchT) -> ArraySignalBatch:
        return model_wrapper.get_logits(batch)


class ActualCausalLogProbsExtractor(SignalExtractor[TextBatch, ActualCausalLogProbsWrapper]):
    """Extracts per-token causal (next-token) log-probabilities for each sequence in the batch.
    The result is ragged: one 1D array per sequence, as sequences have different lengths."""

    def extract(
        self, model_wrapper: ActualCausalLogProbsWrapper[TextBatch], batch: TextBatch
    ) -> RaggedArraySignalBatch:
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
        return model_wrapper.get_causal_logprobs_topk(batch, sampling_parameters=sampling_parameters)


class LastLayerGradientExtractor(SignalExtractor[BatchT, LossGradientModelWrapper]):
    def extract(self, model_wrapper: LossGradientModelWrapper[BatchT], batch: BatchT) -> ArraySignalBatch:
        # Raw last layer gradient shape: (batch_size, out_classes, in_features_last_layer)
        return model_wrapper.get_loss_gradient_wrt_last_layer(batch)


class AllParametersGradientExtractor(SignalExtractor[BatchT, AllParametersGradientModelWrapper]):
    def extract(self, model_wrapper: AllParametersGradientModelWrapper[BatchT], batch: BatchT) -> ArraySignalBatch:
        return model_wrapper.get_loss_gradient_wrt_all_params(batch)


class AllParametersGradientReconstructionErrorExtractor(
    SignalExtractor[BatchT, AllParametersGradientReconstructionErrorModelWrapper]
):
    def extract(  # type: ignore
        self,
        model_wrapper: AllParametersGradientReconstructionErrorModelWrapper[BatchT],
        batch: BatchT,
        target_gradients: BatchT,
        reconstruction_loss: Callable,
        return_gradients: bool = False,
    ) -> float | tuple[float, ArraySignalBatch]:
        return model_wrapper.get_loss_gradient_reconstruction_error(
            batch, target_gradients, reconstruction_loss, return_gradients=return_gradients
        )


class ParameterExtractor(ModelOnlySignalExtractor[ParameterModelWrapper]):
    def extract(self, model_wrapper: ParameterModelWrapper) -> ArraySignalBatch:
        return model_wrapper.get_parameters()


class InputShapeExtractor(SignalExtractor[BatchT, InputShapeModelWrapper]):
    """Extracts the shape of each input sample in a batch."""

    def extract(  # type: ignore
        self, model_wrapper: InputShapeModelWrapper[BatchT], batch: BatchT
    ) -> tuple[int, ...]:
        return model_wrapper.get_input_shape(batch)


class EmbeddingsExtractor(SignalExtractor[BatchT, EmbeddingsModelWrapper]):
    def extract(self, model_wrapper: EmbeddingsModelWrapper[BatchT], batch: BatchT) -> ArraySignalBatch:
        return model_wrapper.get_embeddings(batch)


class TextGenerationExtractor(SignalExtractor[TextBatch, TextGenerationWrapper]):
    def extract(  # type: ignore
        self,
        model_wrapper: TextGenerationWrapper,
        batch: TextBatch | None = None,
        sampling_parameters: TextSamplingParameters = DEFAULT_TEXT_SAMPLING,
    ) -> tuple[list[TextBatch], list[FinishReasons]]:

        model_wrapper.check_sampling_parameters(sampling_parameters)
        return model_wrapper.generate_text(batch=batch, sampling_parameters=sampling_parameters)


class MaskedLMEnergyExtractor(SignalExtractor[TextBatch, MaskedLMEnergyModelWrapper]):
    def __init__(self, n_masks: int = 10, mask_ratio: float = 0.15, seed: int = 0):
        self.n_masks = n_masks
        self.mask_ratio = mask_ratio
        self.seed = seed

    def extract(self, model_wrapper: MaskedLMEnergyModelWrapper[TextBatch], batch: TextBatch) -> ScalarSignalBatch:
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

        logits = model_wrapper.get_logits(batch)  # (batch_size, n_classes)
        labels = model_wrapper.get_true_labels(batch)  # (batch_size,)

        batch_indices = np.arange(len(logits))
        true_class_logits = logits[batch_indices, labels]

        return true_class_logits
