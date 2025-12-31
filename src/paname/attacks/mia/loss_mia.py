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

    @property
    def requires_fitting(self) -> bool:
        return False

    def _compute_batch_mia_score(self, batch: BatchT) -> MIAScore:
        return self._estimator.get_loss(batch)
