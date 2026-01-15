# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

from abc import ABC, abstractmethod
from typing import Generic, TypeVar


BatchT = TypeVar("BatchT")
BatchLossT = TypeVar("BatchLossT")  # TODO type to 1D np.ndarray directly ?
BatchLogitsT = TypeVar("BatchLogitsT")
BatchPredictionT = TypeVar("BatchPredictionT")


class PredEstimator(ABC, Generic[BatchT, BatchPredictionT]):

    @abstractmethod
    def get_predictions(self, batch: BatchT, **kwargs) -> BatchPredictionT:
        """kwargs for inference-time paramerters (e.g. LLM temperature)"""
        raise NotImplementedError


class LossEstimator(ABC, Generic[BatchT, BatchLossT]):

    @abstractmethod
    def get_loss(self, batch: BatchT) -> BatchLossT:
        """Computes loss per sample of the batch, returned as a 1D array (e.g. ensure reduction=None for torch).
        Note that BatchT are required to incorporate both features & labels to compute the loss."""
        raise NotImplementedError


class LogitsEstimator(ABC, Generic[BatchT, BatchLogitsT]):

    @abstractmethod
    def get_logits(self, batch: BatchT) -> BatchLogitsT:
        raise NotImplementedError
