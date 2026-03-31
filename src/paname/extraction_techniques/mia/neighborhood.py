# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

import json
from heapq import nlargest
from typing import Callable

import numpy as np
import torch

from paname.extraction_techniques.mia.base import AbstractMIA, BatchT, MIAScore
from paname.io.dataset import DataloaderBuilder, MIADataset
from paname.signal_extraction.model_wrappers.huggingface_lm import (
    HuggingfaceLanguageModelingWrapper,
)


class NeighborhoodMIA(AbstractMIA[BatchT]):
    """Membership Inference Attack (MIA) based on the loss of the target model
    on neighboring texts. The neighboring texts are computed using a Masked
    Language Model named search model.

    Parameters
    ----------

    model_wrapper:HuggingfaceLanguageModelingWrapper
        The model wrapper capable of computing the loss on a batch of data.
    search_model_wrapper: HuggingfaceLanguageModelingWrapper
        The search model wrapper capable of computing the embeddings of a batch of data.
    token_dropout: float
        The dropout to apply on embeddings of tokens that are modified in order to compute the neighboring texts.
    num_neighbors: int
        Number of neighbors to compute per sample.
    neighbours_batch_size: int
        Size of batch sent to the search model to compute the neighbors. Large batches allow a faster
        execution but can overlead memory.
    path_logs: str
        Path in which the logs will be saved. Logs are dict containing the original texts and all their neighbors
        with their scores. If set to None, no logs are computed.

    Notes
    -----
    - Authors: Mattern et al. (2023)
    - Title: Membership Inference Attacks against Language Models via Neighbourhood Comparison

    """

    requires_fitting: bool = False
    _model_wrapper: HuggingfaceLanguageModelingWrapper

    def __init__(
        self,
        model_wrapper: HuggingfaceLanguageModelingWrapper,
        search_model_wrapper: HuggingfaceLanguageModelingWrapper,
        token_dropout: float,
        num_neighbors: int = 100,
        neighbours_batch_size: int = 100,
        path_logs: str = None,  # type: ignore
    ):

        super().__init__(model_wrapper)
        self._search_model_wrapper = search_model_wrapper
        self._path_logs = path_logs
        self._neighbours_batch_size = neighbours_batch_size
        self._num_neighbors = num_neighbors
        if self._path_logs:
            self.all_logs = []

        self._token_dropout = torch.nn.Dropout(p=token_dropout)
        self.num_batch = 0

    def fit_mia(self, mia_dataset: MIADataset, dataloader_builder: Callable) -> None:
        raise NotImplementedError

    def compute_mia_score(self, mia_dataset: MIADataset, dataloader_builder: DataloaderBuilder[BatchT]) -> MIAScore:
        """Override to save logs if needed.
        TODO: Save logs after each batch in case of overload during computing ?"""

        mia_sores = super().compute_mia_score(mia_dataset, dataloader_builder)
        if self._path_logs:
            with open(self._path_logs, "w") as file:
                json.dump(self.all_logs, file, indent=4)
        return mia_sores

    def _preprocess_text(self, text: str) -> str:
        tokens = self._search_model_wrapper.tokenizer(
            text,
            padding=True,
            truncation=True,
            max_length=self._search_model_wrapper.tokenizer.model_max_length,
            return_tensors="pt",
        ).input_ids.to(self._search_model_wrapper.device)
        return self._search_model_wrapper.tokenizer.batch_decode(tokens, skip_special_tokens=True)[0]

    def compute_batch_mia_score(self, batch: BatchT) -> MIAScore:
        """Compute the MIA score for a batch of data.

        1) Losses for original texts are calculated using the target model.
        2) Embeddings are computed using the search model.
        3) Nighbors are generated using original texts and their embeddings.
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

        batch["text"] = [self._preprocess_text(text) for text in batch["text"]]  # type: ignore

        original_text_losses = self._model_wrapper.get_loss(batch)  # type: ignore
        neighbours = self._generate_neighbours(batch)

        for i, text in enumerate(batch["text"]):  # type: ignore

            i_neighbours = neighbours[i]

            score_neighbours = np.zeros(len(i_neighbours))
            with torch.no_grad():
                for batch_start in range(0, len(i_neighbours), self._neighbours_batch_size):

                    score_neighbours[batch_start : batch_start + self._neighbours_batch_size] = (
                        -self._model_wrapper.get_loss(
                            {"text": i_neighbours[batch_start : batch_start + self._neighbours_batch_size]}
                        )
                    )

            original_text_score = -original_text_losses[i].item()

            if self._path_logs:
                logs = {f"<original_text>: {batch['text'][i]}": original_text_score}  # type: ignore
                for i_n, n in enumerate(i_neighbours):
                    logs[n] = score_neighbours[i_n].item()

                self.all_logs.append(logs)

            all_batch_difference_losses.append(original_text_score - score_neighbours.mean().item())

        return np.array(all_batch_difference_losses)

    def _generate_neighbours(self, batch: BatchT) -> np.ndarray:
        """Generates neighbours for a batch of texts using their embeddings.

        For each texts, each tokens is replaced ten times, giving a total of around 10*num_tokens neighbor candidates.
        A score of similarity between the candidates and the original text is computed and the self._num_neighbors
        closer candidates are chosen.

        Parameters
        ----------

        batch: BatchT
            The batch of texts to evaluate.

        embeddings: HuggingfaceBatchEmbeddings
            The embeddings of the text, computed with the search model.

        Returns
        -------

        batch_scores : np.ndarray
            A 2D list of neighboring texts.
            Shape: `(n_samples, self._num_neighbors)`.
        """

        embeddings = self._search_model_wrapper.get_embeddings(batch)  # type: ignore

        highest_scored_texts = []

        for text, embed in zip(batch["text"], embeddings):  # type: ignore

            text_tokenized = self._search_model_wrapper.tokenizer(
                text,
                padding=True,
                truncation=True,
                max_length=self._search_model_wrapper.tokenizer.model_max_length,
                return_tensors="pt",
            ).input_ids.to(self._search_model_wrapper.device)
            tensor_embed = torch.tensor(embed, device=self._search_model_wrapper.device).unsqueeze(dim=0)

            candidate_scores = dict()
            replacements = dict()

            for batch_start_token_index in range(1, len(text_tokenized[0]), self._neighbours_batch_size):

                batch_size = min(self._neighbours_batch_size, len(text_tokenized[0]) - batch_start_token_index)
                batch_end_token_index = batch_start_token_index + batch_size
                tensor_embeddings = torch.empty(
                    (batch_size, tensor_embed.shape[1], tensor_embed.shape[-1]),
                    dtype=tensor_embed.dtype,
                    device=self._search_model_wrapper.device,
                )

                for i_token, target_token_index in enumerate(range(batch_start_token_index, batch_end_token_index)):
                    mt = torch.cat(
                        (
                            tensor_embed[:, :target_token_index, :],
                            self._token_dropout(tensor_embed[:, target_token_index, :]).unsqueeze(dim=0),
                            tensor_embed[:, target_token_index + 1 :, :],
                        ),
                        dim=1,
                    )
                    tensor_embeddings[i_token] = mt

                with torch.no_grad():
                    token_probs = torch.softmax(
                        self._search_model_wrapper.model(inputs_embeds=tensor_embeddings).logits, dim=2
                    )

                for target_token_index in range(batch_start_token_index, batch_end_token_index):
                    target_token = text_tokenized[0, target_token_index]

                    original_prob = token_probs[0, target_token_index, target_token]

                    top_probabilities, top_candidates = torch.topk(token_probs[:, target_token_index, :], 10, dim=1)

                    for cand, prob in zip(top_candidates[0], top_probabilities[0]):
                        if not cand == target_token:

                            alt = torch.cat(
                                (
                                    text_tokenized[:, :target_token_index],
                                    torch.LongTensor([cand]).unsqueeze(0).to(self._search_model_wrapper.device),
                                    text_tokenized[:, target_token_index + 1 :],
                                ),
                                dim=1,
                            )
                            alt_text = self._search_model_wrapper.tokenizer.batch_decode(alt, skip_special_tokens=True)[
                                0
                            ]
                            candidate_scores[alt_text] = prob / (1 - original_prob)
                            replacements[(target_token_index, cand)] = prob / (1 - original_prob)

            highest_scored_texts.append(
                nlargest(self._num_neighbors, candidate_scores, key=candidate_scores.get)  # type: ignore
            )

        return np.array(highest_scored_texts)
