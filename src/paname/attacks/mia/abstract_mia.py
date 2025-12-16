# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

import itertools
from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any, Callable, Generic, Iterable, TypeVar

from paname.estimator.base import BatchT
from paname.io.dataset import DataloaderBuilder, MIADataset
from paname.signals import SignalExtractor, SignalT


MIAScore = Sequence[float]
SignalT = TypeVar("SignalT")


class AbstractMIA(ABC, Generic[BatchT, SignalT]):

    def __init__(self, estimator: Any):
        self.estimator = estimator

    @abstractmethod
    def fit_mia(self, mia_dataset: MIADataset, dataloader_builder: DataloaderBuilder[BatchT]) -> None:
        raise NotImplementedError

    @abstractmethod
    def compute_mia_score(self, mia_dataset: MIADataset, dataloader_builder: DataloaderBuilder[BatchT]) -> MIAScore:
        # TODO maybe build 2 types of mia : one that need dataset or one which can rely only on dataloader
        raise NotImplementedError

    def compute_signal(
        self,
        dataloader: Iterable[BatchT],
        signal_extractor: SignalExtractor[BatchT, SignalT],
        estimator: Any = None,
    ) -> list[SignalT]:

        estimator = estimator or self.estimator
        # compute loss for batches
        all_batch_losses: list[Iterable[SignalT]] = []
        for batch in dataloader:
            all_batch_losses.append(signal_extractor.extract(estimator, batch))

        # concatenate losses
        losses = list(itertools.chain.from_iterable(all_batch_losses))

        return losses
