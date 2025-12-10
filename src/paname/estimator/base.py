# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

from abc import ABC, abstractmethod
from typing import Generic, TypeVar


BatchT = TypeVar("BatchT")
BatchLossT = TypeVar("BatchLossT")


class LossEstimator(ABC, Generic[BatchT, BatchLossT]):

    @abstractmethod
    def get_loss(self, batch: BatchT) -> BatchLossT:
        raise NotImplementedError


class PredictionEstimator(ABC, Generic[BatchT, BatchLossT]):

    @abstractmethod
    def get_prediction(self, batch: BatchT) -> BatchLossT:
        raise NotImplementedError
