# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

from paname.attacks.mia.abstract_mia import AbstractMIA, MIAScore
from paname.estimator.base import BatchT, LossEstimator
from paname.io.dataset import DataloaderBuilder, MIADataset
from paname.signals import LossSignal, SignalExtractor


class LossMIA(AbstractMIA[BatchT, float]):

    def __init__(self, estimator: LossEstimator, signal_extractor: SignalExtractor | None = None) -> None:
        super().__init__(estimator)
        self.signal_extractor = signal_extractor or LossSignal()

    def fit_mia(self, mia_dataset: MIADataset, dataloader_builder: DataloaderBuilder[BatchT]) -> None:
        raise NotImplementedError

    def compute_mia_score(self, mia_dataset: MIADataset, dataloader_builder: DataloaderBuilder[BatchT]) -> MIAScore:

        # Assume user provided dataloader builder from arrow table dataset
        dataloader = dataloader_builder(mia_dataset)

        # Compute signal, which is used directly as MIA Score
        return self.compute_signal(dataloader, self.signal_extractor)
