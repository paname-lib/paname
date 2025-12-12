# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

from paname.attacks.mia.abstract_mia import AbstractMIA, MIAScore
from paname.estimator.base import BatchT, LossEstimator
from paname.io.dataset import DataloaderBuilder, MIADataset
from .abstract_mia import SignalT


class LossMIA(AbstractMIA[BatchT, float]):

    def __init__(self, estimator: LossEstimator):
        super().__init__(estimator)

    def fit_mia(self, mia_dataset: MIADataset, dataloader_builder: DataloaderBuilder[BatchT]) -> None:
        raise NotImplementedError

    def compute_mia_score(self, mia_dataset: MIADataset, dataloader_builder: DataloaderBuilder[BatchT]) -> MIAScore:
        return self.compute_signal(mia_dataset, dataloader_builder, self.estimator.get_loss)
