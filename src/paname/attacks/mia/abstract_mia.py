# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

import itertools
from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any, Literal

from paname.io.dataset import DataloaderBuilder, MIADataset


MIAScore = Sequence[float]

SignalType = Literal["get_loss"]  # "get_logits", "get_pred"


class AbstractMIA(ABC):

    def __init__(self, estimator: Any):
        self.estimator = estimator

    @abstractmethod
    def fit_mia(self, mia_dataset: MIADataset, dataloader_builder: DataloaderBuilder) -> None:
        # TODO do we pass the dataloader_builder here ?
        raise NotImplementedError

    @abstractmethod
    def compute_mia_score(self, mia_dataset: MIADataset, dataloader_builder: DataloaderBuilder) -> MIAScore:
        # TODO do we pass the dataloader_builder here ?
        raise NotImplementedError

    def compute_signal(
        self, mia_dataset: MIADataset, dataloader_builder: DataloaderBuilder, signal_type: SignalType
    ) -> MIAScore:

        # Compatibility check : TODO should this be protocol-based ?
        if not hasattr(self.estimator, signal_type):
            raise AttributeError(f"The estimator does not implement the method '{signal_type}'")

        # Get signal computation function given by the Mixin (either native or user-defined)
        signal_fn = getattr(self.estimator, signal_type)

        # Assume user provided dataloader builder from arrow table dataset
        dataloader = dataloader_builder(mia_dataset)

        # compute loss for batches$
        all_batch_losses = []
        for batch in dataloader:
            all_batch_losses.append(signal_fn(batch))
        losses = list(itertools.chain.from_iterable(all_batch_losses))

        return losses
