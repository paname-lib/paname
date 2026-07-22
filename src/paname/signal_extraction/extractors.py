# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""
SignalExtractor aims at abstracting away signal extraction for inference techniques.
SignalExtractor handle the typing of signals to extract from pair model+batch.
Formatting is delegated in signal_utils.py.
"""


from abc import ABC, abstractmethod
from typing import Generic

import numpy as np

from paname.signal_extraction.model_wrappers.base import (
    ActualCausalLogProbsWrapper,
    EmbeddingsModelWrapper,
    LogitsAndTrueLabelModelWrapper,
    LogitsModelWrapper,
    LossGradientModelWrapper,
    LossModelWrapper,
    PredictedLabelModelWrapper,
    TextGenerationWrapper,
    TrueLabelModelWrapper,
)
from paname.typing import (
    ArraySignalBatch,
    BatchT,
    LabelSignalBatch,
    ModelWrapperT,
    RaggedArraySignalBatch,
    ScalarSignalBatch,
    SignalBatch,
    TextBatch,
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


class TrueLabelExtractor(SignalExtractor[BatchT, TrueLabelModelWrapper]):
    def extract(self, model_wrapper: TrueLabelModelWrapper[BatchT], batch: BatchT) -> LabelSignalBatch:
        return model_wrapper.get_true_labels(batch)


class PredictedLabelExtractor(SignalExtractor[BatchT, PredictedLabelModelWrapper]):
    def extract(self, model_wrapper: PredictedLabelModelWrapper[BatchT], batch: BatchT) -> LabelSignalBatch:
        return model_wrapper.get_predicted_labels(batch)


class TextExtractor(SignalExtractor[BatchT, object]):
    """Extracts the raw text column from the batch (no inference performed).

    A raw, cacheable signal used by text-modality MIAs (e.g. Zlib) that need the
    source text alongside model outputs. The model wrapper is unused."""

    def extract(self, model_wrapper: object, batch: BatchT) -> list[str]:  # type: ignore[override]
        del model_wrapper  # unused: raw text is read straight from the batch, no inference needed
        return batch["text"]  # type: ignore[index]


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


class LastLayerGradientExtractor(SignalExtractor[BatchT, LossGradientModelWrapper]):
    def extract(self, model_wrapper: LossGradientModelWrapper[BatchT], batch: BatchT) -> ArraySignalBatch:
        # Raw last layer gradient shape: (batch_size, out_classes, in_features_last_layer)
        return model_wrapper.get_loss_gradient_wrt_last_layer(batch)


class EmbeddingsExtractor(SignalExtractor[BatchT, EmbeddingsModelWrapper]):
    def extract(self, model_wrapper: EmbeddingsModelWrapper[BatchT], batch: BatchT) -> ArraySignalBatch:
        return model_wrapper.get_embeddings(batch)


class TextGenerationExtractor(SignalExtractor[BatchT, TextGenerationWrapper]):
    def extract(  # type: ignore
        self,
        model_wrapper: TextGenerationWrapper,
        num_samples: int,
        max_new_tokens: int,
        initial_temp: float,
        top_k: int,
        batch: BatchT | None = None,
        final_temp: float | None = None,
    ) -> list[str]:

        return model_wrapper.generate_text(batch, num_samples, max_new_tokens, initial_temp, final_temp, top_k)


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
