# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

import abc
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F
import transformers
from torch.utils.data import DataLoader

from paname.attacks.mia.abstract_mia import AbstractMIA
from paname.estimator.huggingface_clm import HuggingfaceCLM
from paname.io.dataset import OnMemoryDataset
from paname.signals import ModelLoss


class NeighborhoodAttack(AbstractMIA):

    def __init__(self, target_model: HuggingfaceCLM, n: int, m: int):
        super().__init__(target_model)
        self.n = n  # number of neighboring samples
        self.m = m  # number of replaced tokens for each neighbor
        self.attack_signal = ModelLoss()
        self.g = NeighborGenerator()

    def fit(self, dataloader: DataLoader, membership_label: list[bool] | None = None) -> None:
        pass

    def predict(self, dataloader: DataLoader) -> list[float]:
        """
        For data returned by a data loader, return the list of membership scores
        estimated by the Neighborhood attack. For a data point x, the membership score
        is obtained by perturbing x to create n neighboring samples
        and comparing its loss with the loss average loss of its neighbors.

        :param dataloader: Data loader.
        :return: Membership scores.
        """
        losses = self.attack_signal(self.wrapped_target_model, dataloader)
        all_neighbors = []
        for x, _ in dataloader:
            all_neighbors.append(
                self.g.generate_neighbors(
                    x,
                    self.n,
                    self.m,
                )
            )
        for i in range(self.n):
            dataloader_i = DataLoader(
                OnMemoryDataset([nl[i] for nl in all_neighbors]),  # type: ignore
                batch_size=1,
            )
            losses = [
                l1 - (l2 * (1 / self.n))
                for l1, l2 in zip(losses, self.attack_signal(self.wrapped_target_model, dataloader_i))
            ]
        return losses


@dataclass
class Replacement:
    position: int
    replacement_token: int
    p_swap: float

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, Replacement)
            and self.position == other.position
            and self.replacement_token == other.replacement_token
        )

    def __hash__(self) -> int:
        return hash((self.position, self.replacement_token))


@dataclass
class ReplacementsCandidate:
    replacements: list[Replacement]
    score: float = field(init=False)

    def __post_init__(self):
        self.score = sum([r.p_swap for r in self.replacements])

    def __eq__(self, other: object) -> bool:
        return isinstance(other, ReplacementsCandidate) and frozenset(self.replacements) == frozenset(
            other.replacements
        )

    def __hash__(self) -> int:
        return hash(frozenset(self.replacements))


class NeighborGenerator(abc.ABC):
    def __init__(
        self,
        model_name: str = "google-bert/bert-base-uncased",
    ):
        self.tokenizer = transformers.BertTokenizerFast.from_pretrained(model_name)
        self.model = transformers.BertForMaskedLM.from_pretrained(model_name)
        self.model.eval()

    def generate_neighbors(
        self,
        text: str,
        n: int,
        m: int = 1,
        dropout_p: float = 0.7,
    ) -> list[str]:
        """Generate neighbors using algorithm 1 in https://arxiv.org/pdf/2305.18462.

        :param text: Text.
        :param n: Number of neighbors.
        :return: Number of tokens replaced.
        """
        # TODO: batch ?
        encoding = self.tokenizer(text, return_tensors="pt", return_offsets_mapping=True)
        input_ids = encoding["input_ids"]  # (1, L)
        offset_mapping = encoding["offset_mapping"][0]
        L = input_ids.size(1)

        replacements: dict[int, list[Replacement]] = dict()
        with torch.no_grad():
            # first token / last token should not be swapped (can be discussed for last token ?)
            for i in range(1, L - 1):
                replacements[i] = []
                # get embeddings
                embeddings = self.model.bert.embeddings(input_ids)
                # add dropout
                target_token = input_ids[0, i]
                embeddings = torch.cat(
                    (
                        embeddings[:, :i, :],
                        F.dropout(embeddings[:, i, :], p=dropout_p).unsqueeze(dim=0),
                        embeddings[:, i + 1 :, :],
                    ),
                    dim=1,
                )
                # obtain probability distribution at position i
                token_probs = torch.softmax(self.model(inputs_embeds=embeddings).logits, dim=2)
                # compute p_swap for 6 most likely tokens
                original_prob = token_probs[0, i, target_token]
                top_probabilities, top_candidates = torch.topk(token_probs[:, i, :], 6, dim=1)  # 6 most likely tokens
                for candidate, probability in zip(top_candidates[0], top_probabilities[0]):
                    if not candidate == target_token:
                        if original_prob.item() == 1:
                            p_swap = probability.item() / (1 - 0.9)
                        else:
                            p_swap = probability.item() / (1 - original_prob.item())
                        replacements[i].append(
                            Replacement(position=i, replacement_token=candidate.item(), p_swap=p_swap)  # type: ignore
                        )

            # sample replacement combinations
            num_trials = int(1e3)
            replacements_candidates: list[ReplacementsCandidate] = []
            for _ in range(num_trials):
                # pick m random positions
                swap_positions = np.random.choice(list(replacements.keys()), m, replace=False)
                replacements_candidates.append(ReplacementsCandidate([replacements[i][0] for i in swap_positions]))

            # remove duplicates
            replacements_candidates = list(set(replacements_candidates))
            # keep highest scores
            replacements_candidates = sorted(replacements_candidates, key=lambda c: c.score)[:n]

        # get neighbors
        neighbors = []
        for c in replacements_candidates:
            neighbor = self._write_out_neighbor(
                text,
                offset_mapping=offset_mapping,
                replacements=c.replacements,
            )
            neighbors.append(neighbor)

        return neighbors

    def _write_out_neighbor(self, text: str, offset_mapping: torch.Tensor, replacements: list[Replacement]) -> str:
        """From a string and a list of replacements, generate a neighbor string.

        :param text: Text.
        :param offset_mapping: Offset mapping.
        :param replacements: Replacements.
        :return: Neighbor.
        """
        # get corresponding positions in text
        swaps = [(offset_mapping[r.position], r.replacement_token) for r in replacements]
        # add start of text (before first swap)
        end_prev = 0
        neighbor = ""
        for (start, end), swap_token in swaps:
            # get text corresponding to swap_token
            fill_in = self.tokenizer.decode(swap_token)
            # remove any '##' from prefix
            fill_in = fill_in.replace("##", "")
            neighbor += text[end_prev:start] + fill_in
            end_prev = end
        # add remainder text (after last swap)
        start, end = swaps[-1][0]
        neighbor += text[end:]
        return neighbor
