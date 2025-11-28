from typing import Protocol

import numpy as np


class LossEstimator(Protocol):
    def get_loss(self, batch: dict[str, np.ndarray]) -> np.ndarray:
        pass
