# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

from abc import ABC, abstractmethod
from typing import Generic, TypeVar


BatchT = TypeVar("BatchT")
BatchLossT = TypeVar("BatchLossT")  # TODO type to 1D np.ndarray directly ?
BatchLogitsT = TypeVar("BatchLogitsT")
BatchLogprobsT = TypeVar("BatchLogprobsT")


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


class LogprobsEstimator(ABC, Generic[BatchT, BatchLogprobsT]):

    @abstractmethod
    def get_logprobs(self, batch: BatchT) -> BatchLogprobsT:
        raise NotImplementedError
