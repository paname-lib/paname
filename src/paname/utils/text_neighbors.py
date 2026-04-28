# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

import random

import numpy as np
import torch
from transformers import AutoModelForMaskedLM, AutoTokenizer

from paname.extraction_techniques.mia.base import BatchT
from paname.signal_extraction.model_wrappers.huggingface_lm import (
    HuggingfaceMaskedLMWrapper,
)


# Small epsilon to prevent division by zero
EPS = 1e-10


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

        self._model_wrapper = HuggingfaceMaskedLMWrapper(search_model, search_tokenizer)
        self._neighbors_batch_size = neighbors_batch_size
        self._num_neighbors = num_neighbors

        self._token_dropout = torch.nn.Dropout(p=token_dropout)
        self._max_tokens_to_mask = max_tokens_to_mask

    def generate_neighbors(self, batch: BatchT, topk: int = 10) -> np.ndarray:
        """Generates neighbors for a batch of texts using their embeddings.

        For each text, token positions are perturbed (randomly sampled if max_tokens_to_mask is set),
        giving candidate replacements scored by probability ratio. The top self._num_neighbors
        candidates are kept.

        Parameters
        ----------
        batch: BatchT
            The batch of texts to evaluate.

        topk: int, default=10
            The threshold used for candidate generation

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

            # Clean tensor conversion matching model dtype
            model_dtype = getattr(self._model_wrapper.model, "dtype", torch.float32)
            tensor_embed = torch.as_tensor(embed, dtype=model_dtype, device=self._model_wrapper.device).unsqueeze(dim=0)

            all_positions = list(range(1, len(text_tokenized[0])))
            if self._max_tokens_to_mask is not None and len(all_positions) > self._max_tokens_to_mask:
                positions = sorted(random.sample(all_positions, self._max_tokens_to_mask))
            else:
                positions = all_positions

            candidate_scores = []

            for batch_start in range(0, len(positions), self._neighbors_batch_size):
                batch_positions = positions[batch_start : batch_start + self._neighbors_batch_size]
                b_size = len(batch_positions)

                # Vectorized Tensor Assembly
                tensor_embeddings = tensor_embed.expand(b_size, -1, -1).clone()
                batch_idx = torch.arange(b_size)

                dropped = self._token_dropout(tensor_embeddings[batch_idx, batch_positions, :])
                tensor_embeddings[batch_idx, batch_positions, :] = dropped

                with torch.inference_mode():
                    logits = self._model_wrapper.model(inputs_embeds=tensor_embeddings).logits

                # Slicing the logits before softmax to save VRAM.
                target_logits = logits[batch_idx, batch_positions, :]
                token_probs = torch.softmax(target_logits, dim=-1)

                # Vectorized Score Calculation
                target_tokens = text_tokenized[0, batch_positions]  # Shape: (b_size,)
                original_probs = token_probs[batch_idx, target_tokens]  # Shape: (b_size,)

                top_probabilities, top_candidates = torch.topk(token_probs, topk, dim=-1)

                # Calculate all scores at once (Vectorized math)
                scores = top_probabilities / (1.0 - original_probs.unsqueeze(1) + EPS)

                # Move to CPU exactly once per chunk
                scores_np = scores.cpu().numpy()
                top_candidates_np = top_candidates.cpu().numpy()
                target_tokens_np = target_tokens.cpu().numpy()

                # Extract valid candidates
                for i in range(b_size):
                    for k in range(topk):
                        cand = top_candidates_np[i, k]
                        if cand != target_tokens_np[i]:
                            candidate_scores.append((scores_np[i, k], batch_positions[i], cand))

            # Keep only the top candidates
            candidate_scores.sort(key=lambda x: x[0], reverse=True)
            top_candidates_info = candidate_scores[: self._num_neighbors]

            if top_candidates_info:
                num_cands = len(top_candidates_info)
                # Expand the original text tokenization into a 2D batch tensor
                alt_tensors = text_tokenized.expand(num_cands, -1).clone()

                # Mutate the specific tokens
                for idx, (_score, target_idx, cand) in enumerate(top_candidates_info):
                    alt_tensors[idx, target_idx] = cand

                # Decode all sequences concurrently in C/Rust using batch_decode!
                final_texts = self._model_wrapper.tokenizer.batch_decode(alt_tensors, skip_special_tokens=True)
            else:
                final_texts = []

            highest_scored_texts.append(final_texts)

        return np.array(highest_scored_texts)
