# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any, Callable

from paname.io.dataset import MIADataset


MIAScore = Sequence[float]


class AbstractMIA(ABC):

    def __init__(self, estimator: Any):
        self.estimator = estimator

    @abstractmethod
    def fit(self, mia_dataset: MIADataset, dataloader_builder: Callable) -> None:
        raise NotImplementedError

    @abstractmethod
    def predict(self, mia_dataset: MIADataset, dataloader_builder: Callable) -> MIAScore:
        raise NotImplementedError
