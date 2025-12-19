# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

import itertools
from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any, Generic, TypeVar

from paname.io.dataset import DataloaderBuilder, MIADataset


MIAScore = Sequence[float]
SignalT = TypeVar("SignalT")
BatchT = TypeVar("BatchT")


class AbstractMIA(ABC, Generic[BatchT, SignalT]):

    def __init__(self, estimator: Any):
        self.estimator = estimator

    @abstractmethod
    def fit_mia(self, mia_dataset: MIADataset, dataloader_builder: DataloaderBuilder[BatchT]) -> None:
        raise NotImplementedError

    @abstractmethod
    def compute_batch_mia_score(self, batch: BatchT) -> MIAScore:
        raise NotImplementedError

    def compute_mia_score(self, mia_dataset: MIADataset, dataloader_builder: DataloaderBuilder[BatchT]) -> MIAScore:
        """By default compute_mia_score computes per-batch score.
        Note that this works for mias where we can compute directly this score batch-wise and we do not require the
        full dataset at inference. Which may happen in practice."""
        # TODO maybe build 2 types of mia : one that need dataset or one which can rely only on dataloader

        # Assume user provided dataloader builder from arrow table dataset
        dataloader = dataloader_builder(mia_dataset)

        # compute mia score for each batch separately
        all_batch_mia_score: list[MIAScore] = []
        for batch in dataloader:
            all_batch_mia_score.append(self.compute_batch_mia_score(batch))

        # Return concatenation
        return list(itertools.chain.from_iterable(all_batch_mia_score))
