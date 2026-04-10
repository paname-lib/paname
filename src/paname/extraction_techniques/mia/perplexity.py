# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

from typing import TypeVar

import numpy as np

from paname.extraction_techniques.mia.base import AbstractMIA
from paname.io.dataset import DataloaderBuilder, MIADataset
from paname.signal_extraction.model_wrappers.base import CausalProbsModelWrapper


BatchT = TypeVar("BatchT")
MIAScore = np.ndarray


class PerplexityMIA(AbstractMIA[BatchT]):

    requires_fitting: bool = False
    _model_wrapper: CausalProbsModelWrapper

    def __init__(self, model_wrapper: CausalProbsModelWrapper):
        super().__init__(model_wrapper)

    def fit_mia(self, mia_dataset: MIADataset, dataloader_builder: DataloaderBuilder[BatchT]) -> None:
        pass

    def compute_batch_mia_score(self, batch: BatchT) -> MIAScore:
        """MIA score per sample is opposite of perplexity so that members mia_score > non-members mia_score.

        See: https://huggingface.co/docs/transformers/perplexity"""
        causal_probs = np.array([probs.mean() for probs in self._model_wrapper.get_causal_probs(batch)])
        perplexity = np.exp(-causal_probs)
        return -perplexity
