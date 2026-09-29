# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""
SignalExtractor aims at abstracting away signal extraction for inference techniques.
SignalExtractor handle the typing of signals to extract from pair model+batch.
Formatting is delegated in signal_utils.py.
"""


from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Generic, TypeAlias, TypeVar

import numpy as np

from paname.signal_extraction.model_wrappers.base import (
    ActualCausalLogProbsWrapper,
    LogitsAndTrueLabelModelWrapper,
    LogitsModelWrapper,
    LossGradientModelWrapper,
    LossModelWrapper,
    PredictedLabelModelWrapper,
    RaggedArraySignalBatch,
    TextGenerationWrapper,
    TrueLabelModelWrapper,
)

BatchT = TypeVar("BatchT")
ModelWrapperT = TypeVar("ModelWrapperT")

Signal: TypeAlias = np.ndarray | RaggedArraySignalBatch | list[str]


class SignalExtractor(ABC, Generic[BatchT, ModelWrapperT]):
    """Encapsulates how to extract and format signals from a pair model+batch.
    Attacks leverage SignalExtractor to be as agnostic as possible to the pair model+batch.
    """

    @abstractmethod
    def extract(self, model_wrapper: ModelWrapperT, batch: BatchT) -> Signal:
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
        Signal
            Signal on the form of a np.ndarray of shape (batch_size, D), a ragged
            array of per-token log-probabilities, or a list of raw text.
        """
        ...


## ---------------------------------------------------------
## Batch Data (no inference performed)
## ---------------------------------------------------------


class TrueLabelExtractor(SignalExtractor[BatchT, TrueLabelModelWrapper]):
    def extract(self, model_wrapper: TrueLabelModelWrapper, batch: BatchT) -> np.ndarray:
        return model_wrapper.get_true_labels(batch)


class PredictedLabelExtractor(SignalExtractor[BatchT, PredictedLabelModelWrapper]):
    def extract(self, model_wrapper: PredictedLabelModelWrapper, batch: BatchT) -> np.ndarray:
        return model_wrapper.get_predicted_labels(batch)


@dataclass(frozen=True)
class TextExtractor(SignalExtractor[BatchT, object]):
    """Extracts the raw text column from the batch (no inference performed)."""

    column: str = "text"

    def extract(self, model_wrapper: object, batch: BatchT) -> list[str]:
        return batch[self.column]  # type: ignore[index]


## ---------------------------------------------------------
## Raw Signals (1D np array)
## ---------------------------------------------------------


class LossExtractor(SignalExtractor[BatchT, LossModelWrapper]):
    def extract(self, model_wrapper: LossModelWrapper, batch: BatchT) -> np.ndarray:
        return model_wrapper.get_loss(batch)


## ---------------------------------------------------------
## Raw Signals (ND np array, N>1)
## ---------------------------------------------------------


class LogitsExtractor(SignalExtractor[BatchT, LogitsModelWrapper]):
    def extract(self, model_wrapper: LogitsModelWrapper, batch: BatchT) -> np.ndarray:
        return model_wrapper.get_logits(batch)


class ActualCausalLogProbsExtractor(SignalExtractor[BatchT, ActualCausalLogProbsWrapper]):
    """Extracts per-token causal (next-token) log-probabilities for each sequence in the batch.
    The result is ragged: one 1D array per sequence, as sequences have different lengths."""

    def extract(self, model_wrapper: ActualCausalLogProbsWrapper, batch: BatchT) -> RaggedArraySignalBatch:
        return model_wrapper.get_causal_logprobs(batch)


class LastLayerGradientExtractor(SignalExtractor[BatchT, LossGradientModelWrapper]):
    def extract(self, model_wrapper: LossGradientModelWrapper, batch: BatchT) -> np.ndarray:
        # Raw last layer gradient shape: (batch_size, out_classes, in_features_last_layer)
        return model_wrapper.get_loss_gradient_wrt_last_layer(batch)


class TextGenerationExtractor(SignalExtractor[BatchT, TextGenerationWrapper]):
    def extract(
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

    def extract(self, model_wrapper: LogitsAndTrueLabelModelWrapper, batch: BatchT) -> np.ndarray:

        logits = model_wrapper.get_logits(batch)  # (batch_size, n_classes)
        labels = model_wrapper.get_true_labels(batch)  # (batch_size,)

        batch_indices = np.arange(len(logits))
        true_class_logits = logits[batch_indices, labels]

        return true_class_logits
