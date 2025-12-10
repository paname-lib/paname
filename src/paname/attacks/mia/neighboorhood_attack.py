# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

from typing import Callable

import numpy as np

from paname.attacks.mia.abstract_mia import AbstractMIA, MIAScore
from paname.estimator.base import LossEstimator
from paname.io.dataset import MIADataset


def build_dummy_neighbor(x: dict[str, str]):
    """Non-batchable for now"""
    x["text"] = "aaa" + x["text"]
    return x


class NeighboorhoodMIA(AbstractMIA):

    def __init__(self, estimator: LossEstimator):
        super().__init__(estimator)

    def fit(self, mia_dataset: MIADataset, dataloader_builder: Callable) -> None:
        raise NotImplementedError

    def predict(self, mia_dataset: MIADataset, dataloader_builder: Callable) -> MIAScore:

        # Build neighboorhood dataset
        neighboor_dataset = mia_dataset.map(build_dummy_neighbor, batched=False)

        # Assume user provided dataloader builder from arrow table dataset
        dataloader = dataloader_builder(mia_dataset)
        dataloader_neighboor = dataloader_builder(neighboor_dataset)

        # compute loss for batches
        all_batch_difference_losses = []
        for batch, batch_neighboor in zip(dataloader, dataloader_neighboor):
            all_batch_difference_losses.append(
                np.array(self.estimator.get_loss(batch)) - np.array(self.estimator.get_loss(batch_neighboor))
            )

        return [loss for batch_losses in all_batch_difference_losses for loss in batch_losses]
