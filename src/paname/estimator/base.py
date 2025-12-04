# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

from abc import ABC, abstractmethod
from typing import Any

import numpy as np


class LossEstimator(ABC):
    @abstractmethod
    def get_loss(self, batch: Any) -> np.ndarray:  # TODO is it any or do we add an abstrat class here ?
        raise NotImplementedError
