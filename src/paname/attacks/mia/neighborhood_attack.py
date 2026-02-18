# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

from typing import Callable
from tqdm import tqdm
from datasets import Dataset
from heapq import nlargest
import torch
import numpy as np
import json

from paname.attacks.mia.abstract_mia import AbstractMIA, MIAScore, BatchT
from paname.signal_extractor.huggingface_language_modeling_signal_extractor import (
    HuggingfaceLanguageModelingSignalExtractor,
)
from paname.io.dataset import MIADataset, DataloaderBuilder


class NeighborhoodMIA(AbstractMIA):

    def __init__(
        self,
        signal_extractor: HuggingfaceLanguageModelingSignalExtractor,
        search_signal_extractor: HuggingfaceLanguageModelingSignalExtractor,
        token_dropout: float,
        path_logs: str = None
    ):

        super().__init__(signal_extractor)
        self._search_signal_extractor = search_signal_extractor
        self._path_logs = path_logs
        if self._path_logs:
            self.all_logs = []

        self._token_dropout = torch.nn.Dropout(p=token_dropout)

    def fit_mia(self, mia_dataset: MIADataset, dataloader_builder: Callable) -> None:
        raise NotImplementedError

    def compute_mia_score(self, mia_dataset: MIADataset, dataloader_builder: DataloaderBuilder[BatchT]) -> MIAScore:
        mia_sores = super().compute_mia_score(mia_dataset, dataloader_builder)
        if self._path_logs:
            with open(self._path_logs, 'w') as file:
                json.dump(self.all_logs, file, indent=4)
        return mia_sores

    def compute_batch_mia_score(self, batch: BatchT) -> MIAScore:

        # compute loss for batches
        all_batch_difference_losses = []

        original_text_losses = self._signal_extractor.get_loss(batch)
        embeddings = self._search_signal_extractor.get_embeddings(batch)
        neighbours = self._generate_neighbours(batch, embeddings)

        for i, text in enumerate(batch["text"]):

            i_neighbours = [n.replace(" [SEP]", " ").replace("[CLS] ", " ") for n in neighbours[i]]


            tok_orig = self._search_signal_extractor.tokenizer(text, padding = True, truncation = True, max_length = 512, return_tensors='pt').input_ids.to('cuda:0')
            orig_dec = self._search_signal_extractor.tokenizer.batch_decode(tok_orig, skip_special_tokens=False)[0].replace(" [SEP]", " ").replace("[CLS] ", " ")

            score_neighbours =  - self._signal_extractor.get_loss({"text": i_neighbours})

            original_text_score = - original_text_losses[i].item()
            sum_neigh_scores = 0
            
            if self._path_logs:
                logs = {f'<original_text>: {orig_dec}': original_text_score}
                for i_n, n in enumerate(i_neighbours):
                    logs[n] = score_neighbours[i_n].item()

            if self._path_logs:
                self.all_logs.append(logs)

            all_batch_difference_losses.append(original_text_score - score_neighbours.mean().item())

        return np.array(all_batch_difference_losses)

    def _generate_neighbours(self, batch, embeddings):

        highest_scored_texts = []

        for text, embed in zip(batch["text"], embeddings):

            text_tokenized = self._search_signal_extractor.tokenizer(text, padding = True, truncation = True, max_length = 512, return_tensors='pt').input_ids.to('cuda:0')

            candidate_scores = dict()
            replacements = dict()

            for target_token_index in list(range(len(text_tokenized[0,:])))[1:]:

                target_token = text_tokenized[0,target_token_index]
                tensor_embeddings = torch.tensor(embed, device='cuda:0').unsqueeze(dim=0)
                tensor_embeddings = torch.cat((tensor_embeddings[:,:target_token_index,:], self._token_dropout(tensor_embeddings[:,target_token_index,:]).unsqueeze(dim=0), tensor_embeddings[:,target_token_index+1:,:]), dim=1)
                
                token_probs = torch.softmax(self._search_signal_extractor.model(inputs_embeds=tensor_embeddings).logits, dim=2)

                original_prob = token_probs[0, target_token_index, target_token]

                top_probabilities, top_candidates = torch.topk(token_probs[:,target_token_index,:], 10, dim=1)

                for cand, prob in zip(top_candidates[0], top_probabilities[0]):
                    if not cand == target_token:

                        alt = torch.cat((text_tokenized[:,:target_token_index], torch.LongTensor([cand]).unsqueeze(0).to('cuda:0'), text_tokenized[:,target_token_index+1:]), dim=1)
                        alt_text = self._search_signal_extractor.tokenizer.batch_decode(alt)[0]
                        candidate_scores[alt_text] = prob/(1-original_prob)
                        replacements[(target_token_index, cand)] = prob/(1-original_prob)

            
            highest_scored_texts.append(nlargest(100, candidate_scores, key = candidate_scores.get))



        return highest_scored_texts
