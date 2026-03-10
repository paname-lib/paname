# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

from typing import TypeVar

import numpy as np

from paname.attacks.mia.base import AbstractMIA
from paname.io.dataset import DataloaderBuilder, MIADataset
from paname.signal_extraction.estimators.base import PerplexityEstimator


BatchT = TypeVar("BatchT")
PerplexityScore = np.ndarray


class PerplexityMIA(AbstractMIA[BatchT]):

    requires_fitting: bool = False
    _estimator: PerplexityEstimator

    def __init__(self, estimator: PerplexityEstimator):
        super().__init__(estimator)

    def fit_mia(self, mia_dataset: MIADataset, dataloader_builder: DataloaderBuilder[BatchT]) -> None:
        # TODO does running fit_mia in PerplexityMIA implictely indicate the use of shadow models ?
        raise NotImplementedError

    def compute_batch_mia_score(self, batch: BatchT) -> PerplexityScore:
        """MIA score per sample is opposite of perplexity so that members mia_score > non-members mia_score."""
        return -self._estimator.get_perplexity(batch)
