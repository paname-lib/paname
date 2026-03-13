# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

from typing import TypeVar

import numpy as np

from paname.extraction_techniques.mia.base import AbstractMIA, MIACard
from paname.io.dataset import DataloaderBuilder, MIADataset
from paname.signal_extraction.estimators.base import PerplexityEstimator


BatchT = TypeVar("BatchT")
MIAScore = np.ndarray


class PerplexityMIA(AbstractMIA[BatchT]):

    requires_fitting: bool = False
    _estimator: PerplexityEstimator

    attack_card = MIACard(
        name="...",
        paper_link="...",
        year=2018,
        description="Score based MIA using the perplexity.",
        required_model_access="Black-Box",
        requires_retraining=False,
        fit_data_requirement="none",
        data_modality="agnostic",
        threat_model_description="Requires access to the target model's loss values for given inputs.",
    )

    def __init__(self, estimator: PerplexityEstimator):
        super().__init__(estimator)

    def fit_mia(self, mia_dataset: MIADataset, dataloader_builder: DataloaderBuilder[BatchT]) -> None:
        pass

    def compute_batch_mia_score(self, batch: BatchT) -> MIAScore:
        """MIA score per sample is opposite of perplexity so that members mia_score > non-members mia_score."""
        return -self._estimator.get_perplexity(batch)
