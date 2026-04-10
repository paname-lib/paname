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


class MinKProbMIA(AbstractMIA[BatchT]):

    requires_fitting: bool = False
    _model_wrapper: CausalProbsModelWrapper

    def __init__(self, model_wrapper: CausalProbsModelWrapper, k: int = 10):
        super().__init__(model_wrapper)
        self.k = k

    def fit_mia(self, mia_dataset: MIADataset, dataloader_builder: DataloaderBuilder[BatchT]) -> None:
        pass

    def compute_batch_mia_score(self, batch: BatchT) -> MIAScore:
        causal_probs = self._model_wrapper.get_causal_probs(batch)
        [probs.sort() for probs in causal_probs]
        # Sort ascending: least likely tokens have the most negative log-likelihood
        min_k_probs = np.zeros(len(causal_probs))
        for i, probs in enumerate(causal_probs):
            n_kept = max(1, int(len(probs) * self.k / 100))
            min_k_probs[i] = probs[:n_kept].mean()
        return min_k_probs
