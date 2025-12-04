# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

from abc import ABC, abstractmethod
from typing import Any

import numpy as np


class LossEstimator(ABC):
    @abstractmethod
    def get_loss(self, batch: Any) -> np.ndarray:
        raise NotImplementedError
