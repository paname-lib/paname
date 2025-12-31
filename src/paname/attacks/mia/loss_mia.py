# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

from typing import Sequence, TypeVar

from paname.attacks.mia.abstract_mia import AbstractMIA
from paname.estimator.base import LossEstimator
from paname.io.dataset import DataloaderBuilder, MIADataset


BatchT = TypeVar("BatchT")
MIAScore = Sequence[float]


class LossMIA(AbstractMIA[BatchT]):

    def __init__(self, estimator: LossEstimator):
        super().__init__(estimator)

    def fit_mia_from_dataset(self, mia_dataset: MIADataset, dataloader_builder: DataloaderBuilder[BatchT]) -> None:
        raise NotImplementedError

    def compute_batch_mia_score(self, batch: BatchT) -> MIAScore:
        return self.estimator.get_loss(batch)
