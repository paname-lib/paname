# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

from typing import Callable

from paname.attacks.mia.abstract_mia import AbstractMIA, MIAScore
from paname.estimator.base import LossEstimator
from paname.io.dataset import MIADataset


class LossMIA(AbstractMIA):

    def __init__(self, estimator: LossEstimator):
        super().__init__(estimator)

    def fit(self, mia_dataset: MIADataset, dataloader_builder: Callable) -> None:
        raise NotImplementedError

    def predict(self, mia_dataset: MIADataset, dataloader_builder: Callable) -> MIAScore:
        # TODO do we pass the dataloader_builder here ?

        # Assume user provided dataloader builder from arrow table dataset
        dataloader = dataloader_builder(mia_dataset)

        # compute loss for batches$
        all_batch_losses = []
        for batch in dataloader:
            all_batch_losses.append(self.estimator.get_loss(batch))

        return [loss for batch_losses in all_batch_losses for loss in batch_losses]
