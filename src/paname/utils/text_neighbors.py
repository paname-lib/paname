# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

import random

import numpy as np
import torch
from transformers import AutoModelForMaskedLM, AutoTokenizer

from paname.extraction_techniques.mia.base import BatchT
from paname.signal_extraction.model_wrappers.huggingface_lm import (
    HuggingfaceLanguageModelingWrapper,
)


class TextNeighborGenerator:
    """Neighbors generator using a Masked Language Model to compute the emebeddings and predict tokens close to the
    originals.

    Parameters
    ----------

    model_name: str
        Name or path of the MLM to use for neighbor generation (e.g. "bert-base-uncased",
        "distilbert-base-uncased", "roberta-base", "prajjwal1/bert-tiny").
    token_dropout: float
        The dropout to apply on embeddings of tokens that are modified in order to compute the neighboring texts.
    num_neighbors: int
        Number of neighbors to compute per sample.
    neighbors_batch_size: int
        Size of batch sent to the search model to compute the neighbors. Large batches allow a faster
        execution but can overlead memory.
    max_tokens_to_mask: int or None
        Maximum number of token positions to perturb per sample. Positions are chosen uniformly at random
        across the sequence (excluding special tokens at position 0). If None, all positions are used.

    Notes
    -----
    - Authors: Mattern et al. (2023)
    - Title: Membership Inference Attacks against Language Models via neighborhood Comparison

    """

    def __init__(
        self,
        model_name: str = "bert-base-uncased",
        token_dropout: float = 0.7,
        num_neighbors: int = 100,
        neighbors_batch_size: int = 25,
        max_tokens_to_mask: int | None = None,
    ):
        search_tokenizer = AutoTokenizer.from_pretrained(model_name)
        search_model = AutoModelForMaskedLM.from_pretrained(model_name)
        search_tokenizer.model_max_length = search_model.config.max_position_embeddings

        self._model_wrapper = HuggingfaceLanguageModelingWrapper(search_model, search_tokenizer, mlm=True)
        self._neighbors_batch_size = neighbors_batch_size
        self._num_neighbors = num_neighbors

        self._token_dropout = torch.nn.Dropout(p=token_dropout)
        self._max_tokens_to_mask = max_tokens_to_mask

    def generate_neighbors(self, batch: BatchT) -> np.ndarray:
        """Generates neighbors for a batch of texts using their embeddings.

        For each text, token positions are perturbed (randomly sampled if max_tokens_to_mask is set),
        giving candidate replacements scored by probability ratio. The top self._num_neighbors
        candidates are kept.

        Parameters
        ----------
        batch: BatchT
            The batch of texts to evaluate.

        Returns
        -------
        batch_scores : np.ndarray
            A 2D array of neighboring texts.
            Shape: `(n_samples, self._num_neighbors)`.
        """

        embeddings = self._model_wrapper.get_embeddings(batch)  # type: ignore

        highest_scored_texts = []

        for text, embed in zip(batch["text"], embeddings):  # type: ignore

            text_tokenized = self._model_wrapper.tokenizer(
                text,
                padding=True,
                truncation=True,
                max_length=self._model_wrapper.tokenizer.model_max_length,
                return_tensors="pt",
            ).input_ids.to(self._model_wrapper.device)

            tensor_embed = torch.tensor(embed, device=self._model_wrapper.device).unsqueeze(dim=0)

            # Select which token positions to mask (skip position 0 = [CLS] / special token)
            all_positions = list(range(1, len(text_tokenized[0])))
            if self._max_tokens_to_mask is not None and len(all_positions) > self._max_tokens_to_mask:
                positions = sorted(random.sample(all_positions, self._max_tokens_to_mask))
            else:
                positions = all_positions

            # Store tuples of (score, target_token_index, candidate_token_id)
            candidate_scores = []

            for batch_start in range(0, len(positions), self._neighbors_batch_size):
                batch_positions = positions[batch_start : batch_start + self._neighbors_batch_size]
                batch_size = len(batch_positions)

                tensor_embeddings = torch.empty(
                    (batch_size, tensor_embed.shape[1], tensor_embed.shape[-1]),
                    dtype=tensor_embed.dtype,
                    device=self._model_wrapper.device,
                )

                for i_token, target_token_index in enumerate(batch_positions):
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
                        self._model_wrapper.model(inputs_embeds=tensor_embeddings).logits, dim=2
                    )

                for i_token, target_token_index in enumerate(batch_positions):
                    target_token = text_tokenized[0, target_token_index]
                    original_prob = token_probs[i_token, target_token_index, target_token]
                    top_probabilities, top_candidates = torch.topk(token_probs[i_token, target_token_index, :], 10)

                    for cand, prob in zip(top_candidates, top_probabilities):
                        if cand != target_token:
                            score = (prob / (1 - original_prob)).item()
                            candidate_scores.append((score, target_token_index, cand.item()))

            # Keep only the top candidates and decode only those
            candidate_scores.sort(key=lambda x: x[0], reverse=True)
            top_candidates_info = candidate_scores[: self._num_neighbors]

            final_texts = []
            for _score, target_token_index, cand in top_candidates_info:
                alt = torch.cat(
                    (
                        text_tokenized[:, :target_token_index],
                        torch.LongTensor([cand]).unsqueeze(0).to(self._model_wrapper.device),
                        text_tokenized[:, target_token_index + 1 :],
                    ),
                    dim=1,
                )
                alt_text = self._model_wrapper.tokenizer.batch_decode(alt, skip_special_tokens=True)[0]
                final_texts.append(alt_text)

            highest_scored_texts.append(final_texts)

        return np.array(highest_scored_texts)
