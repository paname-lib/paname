# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

import itertools
from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any, Callable, Generic, TypeVar

from paname.estimator.base import BatchT
from paname.io.dataset import DataloaderBuilder, MIADataset


MIAScore = Sequence[float]
SignalT = TypeVar("SignalT")


class AbstractMIA(ABC, Generic[BatchT, SignalT]):

    def __init__(self, estimator: Any):
        self.estimator = estimator

    @abstractmethod
    def fit_mia(self, mia_dataset: MIADataset, dataloader_builder: DataloaderBuilder[BatchT]) -> None:
        # TODO do we pass the dataloader_builder here ? Temporarily yes.
        raise NotImplementedError

    @abstractmethod
    def compute_mia_score(self, mia_dataset: MIADataset, dataloader_builder: DataloaderBuilder[BatchT]) -> MIAScore:
        # TODO do we pass the dataloader_builder here ? Temporarily yes.
        raise NotImplementedError

    def compute_signal(
        self,
        mia_dataset: MIADataset,
        dataloader_builder: DataloaderBuilder[BatchT],
        signal_fn: Callable[[BatchT], SignalT],
    ) -> list[SignalT]:

        # Assume user provided dataloader builder from arrow table dataset
        dataloader = dataloader_builder(mia_dataset)

        # compute loss for batches
        all_batch_losses: list[SignalT] = []
        for batch in dataloader:
            all_batch_losses.append(signal_fn(batch))
        losses = list(itertools.chain.from_iterable(all_batch_losses))

        return losses
