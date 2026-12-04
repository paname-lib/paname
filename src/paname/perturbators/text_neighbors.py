# SPDX-FileCopyrightText: 2026 PANAME Consortium (ANSSI, CNIL, Inria and PEReN)
#
# SPDX-License-Identifier: MIT

"""Text-neighbor perturbator based on a Masked Language Model.

This module provides :class:`TextNeighborPerturbator`, which generates synthetic
"neighbors" of text sequences by masking random token positions and filling them
with the nearest tokens predicted by a masked language model. It is used by
neighborhood-based attacks (e.g. :class:`~paname.extraction_techniques.mia.neighborhood.NeighborhoodMIA`)
to perturb their inputs.
"""

import numpy as np
import torch
from transformers import AutoModelForMaskedLM, AutoTokenizer

from paname.config import EPSILON
from paname.perturbators.base import AbstractPerturbator, PerturbationResult
from paname.signal_extraction.model_wrappers.huggingface_lm import (
    HuggingfaceMaskedLMWrapper,
)
from paname.typing import DataMask, TextData


class TextNeighborPerturbator(AbstractPerturbator[TextData]):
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
    neighbors_batch_size: int
        Size of batch sent to the search model to compute the neighbors. Large batches allow a faster
        execution but can overlead memory.
    top_k: int, default=10
        The threshold used for candidate generation
    max_tokens_to_mask: int or None
        Maximum number of token positions to perturb per sample. Positions are chosen uniformly at random
        across the sequence (excluding special tokens at position 0). If None, all positions are used.
    device : str or torch.device or None, default=None
        Device to run the search MLM on (e.g. "cpu", "cuda", "mps").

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
        neighbors_batch_size: int = 25,
        top_k: int = 10,
        max_tokens_to_mask: int | None = None,
        device: str | torch.device | None = None,
    ):
        super().__init__(seed=seed)

        # We can let transformers handle the device mapping as we instantiate the search model in the perturbator.
        search_model_device_map = "auto" if device is None else device

        search_tokenizer = AutoTokenizer.from_pretrained(model_name)
        search_model = AutoModelForMaskedLM.from_pretrained(model_name, device_map=search_model_device_map)
        search_tokenizer.model_max_length = search_model.config.max_position_embeddings

        def preprocess_neighbors(batch: TextData):
            # Embeddings must represent the original tokens. The MLM wrapper's
            # default collator randomly masks tokens for loss extraction.
            return search_tokenizer(
                batch["text"],
                padding=True,
                truncation=True,
                max_length=search_tokenizer.model_max_length,
                return_tensors="pt",
            )

        self._device = search_model.device
        self._model_wrapper = HuggingfaceMaskedLMWrapper(
            search_model, search_tokenizer, custom_preprocess_batch=preprocess_neighbors
        )

        self._neighbors_batch_size = neighbors_batch_size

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
        num_perturb: int,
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

        return scores[:num_perturb]

    def _perturb_single_text(
        self,
        text: str,
        embedding: np.ndarray,
        num_perturb: int,
    ) -> list[str]:
        tokenized = self._tokenize(text)
        tensor_embed = self._prepare_embedding(embedding)

        positions = self._select_positions(tokenized)

        candidate_scores = self._score_candidates(
            tokenized,
            tensor_embed,
            positions,
            num_perturb,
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

    def perturbate(  # pylint: disable=arguments-differ
        self,
        data: TextData,
        num_perturb: int,
    ) -> PerturbationResult[TextData]:
        """Generates neighbors for text data using their embeddings.

        For each text, token positions are perturbed (randomly sampled if max_tokens_to_mask
        is set), giving candidate replacements scored by probability ratio. The top
        ``num_perturb`` candidates are kept per text, rest is padded with empty strings

        Parameters
        ----------
        data : TextData
            The text data to evaluate.
        num_perturb : int
            Number of neighbors (datasetwise perturbations) to generate.

        Returns
        -------
        PerturbationResult[TextData]
            ``perturbations`` is a list of ``num_perturb`` datasets, where perturbation ``k`` is a
            full dataset whose sample ``i`` holds sample ``i``'s ``k``-th neighbor (layout
            ``(num_perturb, B)``). ``masks`` is a list of ``num_perturb`` boolean arrays of
            length ``B``: ``masks[k][i]`` is ``True`` when sample ``i``'s ``k``-th neighbor is
            a real perturbation, and ``False`` when that slot was padded with empty strings
            (because fewer than ``num_perturb`` candidates were generated for that sample).
        """

        embeddings = self._model_wrapper.get_embeddings(data)

        # Per-sample neighbors: real neighbors first, then "" text + False mask flag padding.
        texts_2d: list[list[str]] = []
        real_mask_2d: list[list[bool]] = []
        for text, embedding in zip(data["text"], embeddings, strict=True):
            neighbors = self._perturb_single_text(text, embedding, num_perturb)
            real = [True] * len(neighbors)
            if len(neighbors) < num_perturb:
                neighbors = neighbors + [""] * (num_perturb - len(neighbors))
                real = real + [False] * (num_perturb - len(real))
            texts_2d.append(neighbors)
            real_mask_2d.append(real)

        # Transpose into one dataset (and one mask) per perturbation.
        perturbations: list[TextData] = []
        masks: list[DataMask] = []
        for k in range(num_perturb):
            perturbations.append({"text": [texts_2d[i][k] for i in range(len(texts_2d))]})
            masks.append(np.array([real_mask_2d[i][k] for i in range(len(real_mask_2d))], dtype=bool))

        return PerturbationResult(perturbations=tuple(perturbations), masks=tuple(masks))
