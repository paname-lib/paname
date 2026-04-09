# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

from heapq import nlargest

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
        model_name: str = "bert",
        token_dropout: float = 0.7,
        num_neighbors: int = 100,
        neighbors_batch_size: int = 25,
    ):

        if model_name == "bert":
            search_tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
            search_model = BertForMaskedLM.from_pretrained("bert-base-uncased")
        elif model_name == "distilbert":
            search_tokenizer = DistilBertTokenizer.from_pretrained("distilbert-base-uncased")
            search_model = DistilBertForMaskedLM.from_pretrained("distilbert-base-uncased")
        else:
            search_tokenizer = RobertaTokenizer.from_pretrained("roberta-base")
            search_model = RobertaForMaskedLM.from_pretrained("roberta-base")

        self._model_wrapper = HuggingfaceLanguageModelingWrapper(search_model, search_tokenizer, mlm=True)
        self._neighbors_batch_size = neighbors_batch_size
        self._num_neighbors = num_neighbors

        self._token_dropout = torch.nn.Dropout(p=token_dropout)
        self.num_batch = 0

    def generate_neighbors(self, batch: BatchT) -> np.ndarray:
        """Generates neighbors for a batch of texts using their embeddings.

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

            candidate_scores = dict()
            replacements = dict()

            for batch_start_token_index in range(1, len(text_tokenized[0]), self._neighbors_batch_size):

                batch_size = min(self._neighbors_batch_size, len(text_tokenized[0]) - batch_start_token_index)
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

                for target_token_index in range(batch_start_token_index, batch_end_token_index):
                    target_token = text_tokenized[0, target_token_index]

                    original_prob = token_probs[0, target_token_index, target_token]

                    top_probabilities, top_candidates = torch.topk(token_probs[:, target_token_index, :], 10, dim=1)

                    for cand, prob in zip(top_candidates[0], top_probabilities[0]):
                        if not cand == target_token:

                            alt = torch.cat(
                                (
                                    text_tokenized[:, :target_token_index],
                                    torch.LongTensor([cand]).unsqueeze(0).to(self._model_wrapper.device),
                                    text_tokenized[:, target_token_index + 1 :],
                                ),
                                dim=1,
                            )
                            alt_text = self._model_wrapper.tokenizer.batch_decode(alt, skip_special_tokens=True)[0]
                            candidate_scores[alt_text] = prob / (1 - original_prob)
                            replacements[(target_token_index, cand)] = prob / (1 - original_prob)

            highest_scored_texts.append(
                nlargest(self._num_neighbors, candidate_scores, key=candidate_scores.get)  # type: ignore
            )

        return np.array(highest_scored_texts)
