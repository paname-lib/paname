# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

from paname.io.dataset import Dataset
from paname.metrics import ReconstructionMetrics


class AbstractReconstructionAttack:

    def __init__(self):
        self._is_fitted = False

    def predict(self, dataset: Dataset):
        raise NotImplementedError

    def score(self, dataset: Dataset):
        reconstructions = self.predict(dataset)

        # Compute metrics
        metrics = ReconstructionMetrics(dataset, reconstructions)
        return metrics
