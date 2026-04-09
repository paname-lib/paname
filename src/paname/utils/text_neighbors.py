# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

from heapq import nlargest

from typing import Literal
import numpy as np
import torch
from transformers import (
    BertForMaskedLM,
    BertTokenizer,
    DistilBertForMaskedLM,
    DistilBertTokenizer,
    RobertaForMaskedLM,
    RobertaTokenizer,
)

from paname.extraction_techniques.mia.base import BatchT
from paname.signal_extraction.model_wrappers.huggingface_lm import (
    HuggingfaceLanguageModelingWrapper,
)

MLMModelName = Literal["bert", "distilbert", "roberta-base", "prajjwal1/bert-tiny"]


class TextNeighborGenerator:
    """Neighbors generator using a Masked Language Model to compute the emebeddings and predict tokens close to the
    originals.

    Parameters
    ----------

    model_name: str
        Wether to use bert, distilbert or roberta model to generate neighbors.
        position.
    token_dropout: float
        The dropout to apply on embeddings of tokens that are modified in order to compute the neighboring texts.
    num_neighbors: int
        Number of neighbors to compute per sample.
    neighbors_batch_size: int
        Size of batch sent to the search model to compute the neighbors. Large batches allow a faster
        execution but can overlead memory.

    Notes
    -----
    - Authors: Mattern et al. (2023)
    - Title: Membership Inference Attacks against Language Models via neighborhood Comparison

    """

    def __init__(
        self,
        model_name: MLMModelName = "bert",
        token_dropout: float = 0.7,
        num_neighbors: int = 100,
        neighbors_batch_size: int = 25,
        max_tokens_to_mask: int = 50
    ):
        
        search_tokenizer = BertTokenizer.from_pretrained(model_name)
        search_model = BertForMaskedLM.from_pretrained(model_name)

        self._model_wrapper = HuggingfaceLanguageModelingWrapper(search_model, search_tokenizer, mlm=True)
        self._neighbors_batch_size = neighbors_batch_size
        self._num_neighbors = num_neighbors

        self._token_dropout = torch.nn.Dropout(p=token_dropout)
        self.num_batch = 0
        self._max_tokens_to_mask = max_tokens_to_mask

    def generate_neighbors(self, batch: BatchT) -> np.ndarray:
            """Generates neighbors for a batch of texts using their embeddings.

            For each text, each token is replaced ten times, giving a total of around 10*num_tokens neighbor candidates.
            A score of similarity between the candidates and the original text is computed and the self._num_neighbors
            closer candidates are chosen.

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

                # Store tuples of (score, target_token_index, candidate_token_id)
                candidate_scores = []
                
                # Limit the maximum number of tokens we attempt to mask
                max_idx = min(len(text_tokenized[0]), self._max_tokens_to_mask + 1)

                for batch_start_token_index in range(1, max_idx, self._neighbors_batch_size):
                # for batch_start_token_index in range(1, len(text_tokenized[0]), self._neighbors_batch_size):

                    # batch_size = min(self._neighbors_batch_size, len(text_tokenized[0]) - batch_start_token_index)
                    batch_size = min(self._neighbors_batch_size, max_idx - batch_start_token_index)
                    
                    batch_end_token_index = batch_start_token_index + batch_size
                    tensor_embeddings = torch.empty(
                        (batch_size, tensor_embed.shape[1], tensor_embed.shape[-1]),
                        dtype=tensor_embed.dtype,
                        device=self._model_wrapper.device,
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
                            self._model_wrapper.model(inputs_embeds=tensor_embeddings).logits, dim=2
                        )

                    # Iterate through the chunk to score candidates
                    for i_token, target_token_index in enumerate(range(batch_start_token_index, batch_end_token_index)):
                        target_token = text_tokenized[0, target_token_index]

                        # FIX: Use `i_token` to get probabilities from the sequence where THIS specific token was masked
                        original_prob = token_probs[i_token, target_token_index, target_token]

                        # FIX: Get the top 10 candidates for THIS specific sequence
                        top_probabilities, top_candidates = torch.topk(token_probs[i_token, target_token_index, :], 10)

                        for cand, prob in zip(top_candidates, top_probabilities):
                            if cand != target_token:
                                # Calculate score and defer decoding
                                score = (prob / (1 - original_prob)).item()
                                candidate_scores.append((score, target_token_index, cand.item()))

                # AFTER processing all chunks, find the overall best candidates
                candidate_scores.sort(key=lambda x: x[0], reverse=True)
                top_candidates_info = candidate_scores[:self._num_neighbors]

                # ONLY decode the final top text strings (Massive speedup)
                final_texts = []
                for score, target_token_index, cand in top_candidates_info:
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