# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Extract typed signals from model wrappers and data batches."""

from abc import ABC, abstractmethod
from typing import Generic, TypeVar

import numpy as np

from paname.signal_extraction.model_wrappers.base import (
    ActualCausalLogProbsWrapper,
    EmbeddingsModelWrapper,
    FinishReasons,
    LogitsAndTrueLabelModelWrapper,
    LogitsModelWrapper,
    LossGradientModelWrapper,
    LossModelWrapper,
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
    RaggedArraySignalBatch,
    ScalarSignalBatch,
    TextBatch,
    TopKLogProbsSignalBatch,
)


ExtractorBatchT = TypeVar("ExtractorBatchT", contravariant=True)
ExtractorModelWrapperT = TypeVar("ExtractorModelWrapperT", contravariant=True)
ExtractorSignalBatchT = TypeVar("ExtractorSignalBatchT", covariant=True)


class SignalExtractor(ABC, Generic[ExtractorBatchT, ExtractorModelWrapperT, ExtractorSignalBatchT]):
    """Extract signals from a model wrapper and a data batch.

    The three type parameters describe the batch, model wrapper, and extracted
    signal respectively.
    """

    @abstractmethod
    def extract(self, model_wrapper: ExtractorModelWrapperT, batch: ExtractorBatchT) -> ExtractorSignalBatchT:
        """
        Extracts the signal for a single batch.

        Parameters
        ----------
        model_wrapper : ExtractorModelWrapperT
            Wrapped model.
        batch : ExtractorBatchT
            Data batch.

        Returns
        -------
        ExtractorSignalBatchT
            Signal in the representation defined by the concrete extractor.
        """
        ...


class TrueLabelExtractor(SignalExtractor[BatchT, TrueLabelModelWrapper[BatchT], LabelSignalBatch]):
    def extract(self, model_wrapper: TrueLabelModelWrapper[BatchT], batch: BatchT) -> LabelSignalBatch:
        return model_wrapper.get_true_labels(batch)


class PredictedLabelExtractor(SignalExtractor[BatchT, PredictedLabelModelWrapper[BatchT], LabelSignalBatch]):
    def extract(self, model_wrapper: PredictedLabelModelWrapper[BatchT], batch: BatchT) -> LabelSignalBatch:
        return model_wrapper.get_predicted_labels(batch)


class LossExtractor(SignalExtractor[BatchT, LossModelWrapper[BatchT], ScalarSignalBatch]):
    def extract(self, model_wrapper: LossModelWrapper[BatchT], batch: BatchT) -> ScalarSignalBatch:
        return model_wrapper.get_loss(batch)


class LogitsExtractor(SignalExtractor[BatchT, LogitsModelWrapper[BatchT], ArraySignalBatch]):
    def extract(self, model_wrapper: LogitsModelWrapper[BatchT], batch: BatchT) -> ArraySignalBatch:
        return model_wrapper.get_logits(batch)


class ActualCausalLogProbsExtractor(
    SignalExtractor[TextBatch, ActualCausalLogProbsWrapper[TextBatch], RaggedArraySignalBatch]
):
    """Extracts per-token causal (next-token) log-probabilities for each sequence in the batch.
    The result is ragged: one 1D array per sequence, as sequences have different lengths."""

    def extract(
        self, model_wrapper: ActualCausalLogProbsWrapper[TextBatch], batch: TextBatch
    ) -> RaggedArraySignalBatch:
        return model_wrapper.get_causal_logprobs(batch)


class TopKCausalLogProbsExtractor(
    SignalExtractor[TextBatch, TopKCausalLogProbsWrapper[TextBatch], TopKLogProbsSignalBatch]
):
    """Extracts the top-k next-token log-probabilities at each position of each sequence in the batch.
    The result is ragged: one (token_ids, logprobs) pair per sequence, as sequences have different lengths."""

    def extract(
        self,
        model_wrapper: TopKCausalLogProbsWrapper[TextBatch],
        batch: TextBatch,
        sampling_parameters: TextSamplingParameters = DEFAULT_TEXT_SAMPLING,
    ) -> TopKLogProbsSignalBatch:
        return model_wrapper.get_causal_logprobs_topk(batch, sampling_parameters=sampling_parameters)


class LastLayerGradientExtractor(SignalExtractor[BatchT, LossGradientModelWrapper[BatchT], ArraySignalBatch]):
    def extract(self, model_wrapper: LossGradientModelWrapper[BatchT], batch: BatchT) -> ArraySignalBatch:
        # Raw last layer gradient shape: (batch_size, out_classes, in_features_last_layer)
        return model_wrapper.get_loss_gradient_wrt_last_layer(batch)


class EmbeddingsExtractor(SignalExtractor[BatchT, EmbeddingsModelWrapper[BatchT], ArraySignalBatch]):
    def extract(self, model_wrapper: EmbeddingsModelWrapper[BatchT], batch: BatchT) -> ArraySignalBatch:
        return model_wrapper.get_embeddings(batch)


class TextGenerationExtractor(
    SignalExtractor[TextBatch, TextGenerationWrapper, tuple[list[TextBatch], list[FinishReasons]]]
):
    def extract(
        self,
        model_wrapper: TextGenerationWrapper,
        batch: TextBatch | None = None,
        sampling_parameters: TextSamplingParameters = DEFAULT_TEXT_SAMPLING,
    ) -> tuple[list[TextBatch], list[FinishReasons]]:

        model_wrapper.check_sampling_parameters(sampling_parameters)
        return model_wrapper.generate_text(batch=batch, sampling_parameters=sampling_parameters)


## ---------------------------------------------------------
## Combined Signals
## ---------------------------------------------------------


class TrueClassLogitExtractor(SignalExtractor[BatchT, LogitsAndTrueLabelModelWrapper[BatchT], ScalarSignalBatch]):
    """Extracts the logits corresponding to the true labels.
    Used for both RMIA & LiRA."""

    def extract(self, model_wrapper: LogitsAndTrueLabelModelWrapper[BatchT], batch: BatchT) -> ScalarSignalBatch:

        logits = model_wrapper.get_logits(batch)  # (batch_size, n_classes)
        labels = model_wrapper.get_true_labels(batch)  # (batch_size,)

        batch_indices = np.arange(len(logits))
        true_class_logits = logits[batch_indices, labels]

        return true_class_logits
