# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

from abc import ABC, abstractmethod
from typing import Generic, TypeVar


BatchT = TypeVar("BatchT")
BatchLossT = TypeVar("BatchLossT")
BatchPredictionT = TypeVar("BatchPredictionT")


class BaseEstimator(ABC, Generic[BatchT, BatchPredictionT]):
    """
    kwargs for inference-time paramerters (e.g. LLM temperature)
    """

    @abstractmethod
    def get_prediction(self, batch: BatchT, **kwargs) -> BatchPredictionT:
        raise NotImplementedError


class LossEstimator(ABC, Generic[BatchT, BatchLossT]):

    @abstractmethod
    def get_loss(self, batch: BatchT) -> BatchLossT:
        raise NotImplementedError
