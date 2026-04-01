# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

import numpy as np
from datasets import Dataset

from paname.extraction_techniques.mia.base import AbstractMIA
from paname.io.dataset import DataloaderBuilder, MIADataset
from paname.signal_extraction.model_wrappers.base import CausalProbsModelWrapper
from paname.utils.modality_specific import get_zlib_entropy


# BatchT = TypeVar("BatchT")

MIAScore = np.ndarray
HuggingfaceBatch = Dataset | dict


class ZlibMIA(AbstractMIA[HuggingfaceBatch]):

    requires_fitting: bool = False
    _model_wrapper: CausalProbsModelWrapper

    def __init__(self, model_wrapper: CausalProbsModelWrapper):
        super().__init__(model_wrapper)

    def fit_mia(self, mia_dataset: MIADataset, dataloader_builder: DataloaderBuilder[HuggingfaceBatch]) -> None:
        pass

    def compute_batch_mia_score(self, batch: HuggingfaceBatch) -> MIAScore:
        """MIA score per sample is opposite of perplexity normalized by the zlib entropy."""
        log_probs = np.array([probs.mean() for probs in self._model_wrapper.get_causal_probs(batch)])
        perplexity = np.exp(-log_probs)
        zlib_score = get_zlib_entropy(batch["text"])
        return perplexity / zlib_score  # component-wise division
