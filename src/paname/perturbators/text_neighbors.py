# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

import numpy as np
import torch
from transformers import AutoModelForMaskedLM, AutoTokenizer

from paname.config import EPSILON
from paname.perturbators.base import AbstractPerturbator
from paname.signal_extraction.model_wrappers.huggingface_lm import (
    HuggingfaceMaskedLMWrapper,
)
from paname.typing import BatchMask, TextBatch


class TextNeighborPerturbator(AbstractPerturbator[TextBatch]):
    """Neighbors generator using a Masked Language Model to compute the emebeddings and predict tokens close to the
    originals.

    Parameters
    ----------

    seed: int | None
        seed for reproducibility, None by default
    model_name: str
        Name or path of the MLM to use for neighbor generation (e.g. "bert-base-uncased",
        "distilbert-base-uncased", "roberta-base", "prajjwal1/bert-tiny").
    token_dropout_p: float
        The dropout to apply on embeddings of tokens that are modified in order to compute the neighboring texts.
    num_neighbors: int
        Number of neighbors to compute per sample.
    neighbors_batch_size: int
        Size of batch sent to the search model to compute the neighbors. Large batches allow a faster
        execution but can overlead memory.
    top_k: int, default=10
        The threshold used for candidate generation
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
        seed: int | None = None,
        model_name: str = "bert-base-uncased",
        token_dropout_p: float = 0.7,
        num_neighbors: int = 100,
        neighbors_batch_size: int = 25,
        top_k: int = 10,
        max_tokens_to_mask: int | None = None,
        device: str = "auto",
    ):
        super().__init__(seed=seed)

        search_tokenizer = AutoTokenizer.from_pretrained(model_name)
        search_model = AutoModelForMaskedLM.from_pretrained(model_name)
        search_tokenizer.model_max_length = search_model.config.max_position_embeddings

        self._model_wrapper = HuggingfaceMaskedLMWrapper(search_model, search_tokenizer, device=device)
        self._device = self._model_wrapper.model.device

        self._neighbors_batch_size = neighbors_batch_size
        self._num_neighbors = num_neighbors

        if token_dropout_p < 0.0 or token_dropout_p >= 1.0:
            raise ValueError(f"token_dropout must be in [0, 1), got {token_dropout_p}")
        self.token_dropout_p = token_dropout_p

        self.top_k = top_k

        self._max_tokens_to_mask = max_tokens_to_mask

        self._torch_device_rn_generators = {
            str(self._device): self._make_torch_rn_generator(seed=self.seed, device=self._device)
        }

    def _tokenize(self, text: str) -> torch.Tensor:
        return self._model_wrapper.tokenizer(
            text,
            padding=True,
            truncation=True,
            max_length=self._model_wrapper.tokenizer.model_max_length,
            return_tensors="pt",
        ).input_ids.to(self._device)

    def _prepare_embedding(self, embedding: np.ndarray) -> torch.Tensor:
        model_dtype = getattr(
            self._model_wrapper.model,
            "dtype",
            torch.float32,
        )

        return torch.as_tensor(
            embedding,
            dtype=model_dtype,
            device=self._device,
        ).unsqueeze(dim=0)

    def _select_positions(
        self,
        tokenized: torch.Tensor,
    ) -> list[int]:
        all_positions = list(range(1, len(tokenized[0])))

        if self._max_tokens_to_mask is None or len(all_positions) <= self._max_tokens_to_mask:
            return all_positions

        perm = torch.randperm(
            len(all_positions),
            generator=self._get_or_add_device_torch_rn_generator(self._device),
            device=self._device,
        )

        sampled = sorted(perm[: self._max_tokens_to_mask].tolist())

        return [all_positions[i] for i in sampled]

    def _apply_token_dropout(
        self,
        embeddings: torch.Tensor,
        positions: list[int],
    ) -> torch.Tensor:

        batch_idx = torch.arange(len(positions), device=embeddings.device)

        mask = (
            torch.rand(
                embeddings[batch_idx, positions].shape,
                device=embeddings.device,
                generator=self._get_or_add_device_torch_rn_generator(embeddings.device),
            )
            > self.token_dropout_p
        ).float()

        embeddings[batch_idx, positions] *= mask / (1.0 - self.token_dropout_p)
        return embeddings

    def _score_candidate_batch(
        self,
        tokenized: torch.Tensor,
        embedding: torch.Tensor,
        positions: list[int],
    ) -> list[tuple[float, int, int]]:

        batch_size = len(positions)

        # Duplicate the embedding once for each perturbed position.
        embeddings = embedding.expand(batch_size, -1, -1).clone()
        embeddings = self._apply_token_dropout(embeddings, positions)

        with torch.inference_mode():
            logits = self._model_wrapper.model(inputs_embeds=embeddings).logits

        batch_idx = torch.arange(batch_size, device=logits.device)

        token_probs = torch.softmax(logits[batch_idx, positions], dim=-1)

        target_tokens = tokenized[0, positions]
        original_probs = token_probs[batch_idx, target_tokens]

        top_probs, top_candidates = torch.topk(
            token_probs,
            self.top_k,
            dim=-1,
        )

        scores = top_probs / (1.0 - original_probs.unsqueeze(1) + EPSILON)

        scores = scores.cpu().numpy()
        top_candidates = top_candidates.cpu().numpy()
        target_tokens = target_tokens.cpu().numpy()

        candidate_scores = []
        for i in range(batch_size):
            for score, candidate in zip(scores[i], top_candidates[i], strict=True):
                if candidate != target_tokens[i]:
                    candidate_scores.append((score, positions[i], candidate))

        return candidate_scores

    def _score_candidates(
        self,
        tokenized: torch.Tensor,
        embedding: torch.Tensor,
        positions: list[int],
    ) -> list[tuple[float, int, int]]:
        scores = []

        for start in range(
            0,
            len(positions),
            self._neighbors_batch_size,
        ):
            batch_positions = positions[start : start + self._neighbors_batch_size]

            scores.extend(
                self._score_candidate_batch(
                    tokenized,
                    embedding,
                    batch_positions,
                )
            )

        scores.sort(key=lambda x: x[0], reverse=True)

        return scores[: self._num_neighbors]

    def _perturb_single_text(
        self,
        text: str,
        embedding: np.ndarray,
    ) -> list[str]:
        tokenized = self._tokenize(text)
        tensor_embed = self._prepare_embedding(embedding)

        positions = self._select_positions(tokenized)

        candidate_scores = self._score_candidates(
            tokenized,
            tensor_embed,
            positions,
        )

        return self._build_neighbor_texts(
            tokenized,
            candidate_scores,
        )

    def _build_neighbor_texts(
        self,
        tokenized: torch.Tensor,
        candidate_scores: list[tuple[float, int, int]],
    ) -> list[str]:
        if not candidate_scores:
            return []

        alt_tensors = tokenized.expand(len(candidate_scores), -1).clone()

        for row, (_, position, candidate) in enumerate(candidate_scores):
            alt_tensors[row, position] = candidate

        return self._model_wrapper.tokenizer.batch_decode(
            alt_tensors,
            skip_special_tokens=True,
        )

    def perturbate(self, batch: TextBatch) -> tuple[list[TextBatch], BatchMask]:
        """Generates neighbors for a batch of texts using their embeddings.

        For each text, token positions are perturbed (randomly sampled if max_tokens_to_mask is set),
        giving candidate replacements scored by probability ratio. The top self._num_neighbors
        candidates are kept.

        Parameters
        ----------
        batch: TextBatch
            The batch of texts to evaluate.

        Returns
        -------
        tuple[list[TextBatch], BatchMask]
            A list of ``len(batch["text"])`` text batches: batch ``i`` holds the
            ``self._num_neighbors`` neighbors generated for input ``i`` (layout
            ``B x n_neighbors``). The companion mask is a boolean array of shape
            ``(B,)`` with all values ``True``, as every sample is perturbed.
        """
        embeddings = self._model_wrapper.get_embeddings(batch)

        all_neighbors = [
            self._perturb_single_text(text, embedding)
            for text, embedding in zip(batch["text"], embeddings, strict=True)
        ]
        assert len(all_neighbors[0]) == self._num_neighbors

        # We return a mask of all True, as all samples are perturbed
        return [{"text": batch_neighbors} for batch_neighbors in all_neighbors], np.ones(len(all_neighbors), dtype=bool)
