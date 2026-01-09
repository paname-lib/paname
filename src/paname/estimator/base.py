# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

"""
Abstract base classes (mixins) for model access capabilities.

This module defines composable interfaces that encode what type of access
a model wrapper provides. Attacks declare their requirements by type-hinting
against these ABCs, enabling static verification that a wrapper supports
the required operations.

Design rationale:
    We use ABCs (not Protocols) to enforce explicit inheritance. This ensures
    wrapper authors consciously implement the interface rather than accidentally
    satisfying it through duck typing. See ADR 0001 for full context.

Available mixins:
    - LossEstimator: Provides per-sample loss values
    - LogitsEstimator: Provides model logits/probabilities

Usage example:
    >>> class MyWrapper(LossEstimator[MyBatch, np.ndarray]):
    ...     def get_loss(self, batch: MyBatch) -> np.ndarray:
    ...         return self.model.compute_loss(batch)

    >>> def my_attack(estimator: LossEstimator) -> float:
    ...     # Type checker ensures estimator has get_loss()
    ...     losses = estimator.get_loss(batch)
"""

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
