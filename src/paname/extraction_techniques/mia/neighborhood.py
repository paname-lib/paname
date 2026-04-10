# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

import json
from typing import Callable

import numpy as np

from paname.extraction_techniques.mia.base import AbstractMIA, BatchT, MIAScore
from paname.io.dataset import DataloaderBuilder, MIADataset
from paname.signal_extraction.model_wrappers.huggingface_lm import (
    HuggingfaceLanguageModelingWrapper,
)
from paname.utils.text_neighbors import TextNeighborGenerator


class NeighborhoodMIA(AbstractMIA[BatchT]):
    """Membership Inference Attack (MIA) based on the loss of the target model
    on neighboring texts. The neighboring texts are computed using a Masked
    Language Model named search model.

    Parameters
    ----------

    model_wrapper:HuggingfaceLanguageModelingWrapper
        The model wrapper capable of computing the loss on a batch of data.
    neighbor_generator: TextNeighborGenerator
        The neighbors generator.
    neighbors_batch_size: int
        Size of batch of neighbors sent to the model to compute the losses. Large batches allow a faster
        execution but can overlead memory.
    path_logs: str
        Path in which the logs will be saved. Logs are dict containing the original texts and all their neighbors
        with their scores. If set to None, no logs are computed.

    Notes
    -----
    - Authors: Mattern et al. (2023)
    - Title: Membership Inference Attacks against Language Models via neighborhood Comparison

    """

    requires_fitting: bool = False
    _model_wrapper: HuggingfaceLanguageModelingWrapper

    def __init__(
        self,
        model_wrapper: HuggingfaceLanguageModelingWrapper,
        custom_neighbor_generator: TextNeighborGenerator | None = None,
        neighbors_batch_size: int = 25,
        path_logs: str = None,  # type: ignore
    ):

        super().__init__(model_wrapper)
        if custom_neighbor_generator is None:
            self._neighbor_generator = TextNeighborGenerator()
        else:
            self._neighbor_generator = custom_neighbor_generator
        self._neighbors_batch_size = neighbors_batch_size
        self._path_logs = path_logs
        if self._path_logs:
            self.all_logs = []

    def fit_mia(self, mia_dataset: MIADataset, dataloader_builder: Callable) -> None:
        raise NotImplementedError

    def compute_mia_score(self, mia_dataset: MIADataset, dataloader_builder: DataloaderBuilder[BatchT]) -> MIAScore:
        """Override to save logs if needed.
        TODO: Save logs after each batch in case of overload during computing ?"""

        mia_scores = super().compute_mia_score(mia_dataset, dataloader_builder)
        if self._path_logs:
            with open(self._path_logs, "w") as file:
                json.dump(self.all_logs, file, indent=4)
        return mia_scores

    def compute_batch_mia_score(self, batch: BatchT) -> MIAScore:
        """Compute the MIA score for a batch of data.

        1) Losses for original texts are calculated using the target model.
        2) Embeddings are computed using the search model.
        3) Nighbors are generated using the neighbor generator.
        4) Losses for all neighbors are computed, logs for the batch are generated if needed.
        5) MIA scores are calculated using losses of original texts and losses of their neighbors.

        Parameters
        ----------

        batch : BatchT
            The batch of data to evaluate.

        Returns
        -------

        batch_scores : np.ndarray
            A 1D array of MIA scores for the batch.
            Shape: `(n_samples,)`.
        """

        # compute loss for batches
        all_batch_difference_losses = []
        original_text_losses = self._model_wrapper.get_loss(batch)  # type: ignore
        neighbors = self._neighbor_generator.generate_neighbors(batch)

        for i in range(len(batch["text"])):  # type: ignore

            i_neighbors = neighbors[i]

            score_neighbors = np.zeros(len(i_neighbors))
            for batch_start in range(0, len(i_neighbors), self._neighbors_batch_size):

                score_neighbors[batch_start : batch_start + self._neighbors_batch_size] = -self._model_wrapper.get_loss(
                    {"text": i_neighbors[batch_start : batch_start + self._neighbors_batch_size]}
                )

            original_text_score = -original_text_losses[i].item()

            all_batch_difference_losses.append(original_text_score - score_neighbors.mean().item())

            if self._path_logs:
                logs = {f"<original_text>: {batch['text'][i]}": original_text_score}  # type: ignore
                for i_n, n in enumerate(i_neighbors):
                    logs[n] = score_neighbors[i_n].item()

                self.all_logs.append(logs)

        return np.array(all_batch_difference_losses)
