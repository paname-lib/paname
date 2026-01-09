# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

from abc import ABC, abstractmethod
from typing import Generic, TypeVar


BatchT = TypeVar("BatchT")
BatchLossT = TypeVar("BatchLossT")
BatchLogitsT = TypeVar("BatchLogitsT")


class LossEstimator(ABC, Generic[BatchT, BatchLossT]):

    @abstractmethod
    def get_loss(self, batch: BatchT) -> BatchLossT:
        raise NotImplementedError


class LogitsEstimator(ABC, Generic[BatchT, BatchLogitsT]):

    @abstractmethod
    def get_logits(self, batch: BatchT) -> BatchLogitsT:
        raise NotImplementedError
