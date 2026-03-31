# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

# pylint: disable=redefined-outer-name

import argparse
import json
from heapq import nlargest

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BatchEncoding,
    BertForMaskedLM,
    BertTokenizer,
)

from paname.extraction_techniques.mia.neighborhood import NeighborhoodMIA
from paname.io.dataset import MIADataset
from paname.signal_extraction.model_wrappers.huggingface_lm import (
    HuggingfaceLanguageModelingWrapper,
)


def preprocess_text(batch: BatchEncoding, search_model_wrapper: HuggingfaceLanguageModelingWrapper) -> dict:
    preprocessed_texts = []

    for text in batch["text"]:  # type: ignore
        tokens = search_model_wrapper.tokenizer(
            text,
            padding=True,
            truncation=True,
            max_length=search_model_wrapper.tokenizer.model_max_length,
            return_tensors="pt",
        ).input_ids.to(search_model_wrapper.device)

        preprocessed_texts.append(search_model_wrapper.tokenizer.batch_decode(tokens, skip_special_tokens=True)[0])

    return {"text": preprocessed_texts}


def generate_neighbors(batch: object) -> np.ndarray:
    """Generates neighbours for a batch of texts using their embeddings.

    For each texts, each tokens is replaced ten times, giving a total of around 10*num_tokens neighbor candidates.
    A score of similarity between the candidates and the original text is computed and the num_neighbors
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
        Shape: `(n_samples, num_neighbors)`.
    """

    embeddings = search_model_wrapper.get_embeddings(batch)  # type: ignore

    highest_scored_texts = []

    for text, embed in zip(batch["text"], embeddings):  # type: ignore

        text_tokenized = search_model_wrapper.tokenizer(
            text,
            padding=True,
            truncation=True,
            max_length=search_model_wrapper.tokenizer.model_max_length,
            return_tensors="pt",
        ).input_ids.to(search_model_wrapper.device)
        tensor_embed = torch.tensor(embed, device=search_model_wrapper.device).unsqueeze(dim=0)

        candidate_scores = dict()
        replacements = dict()

        for batch_start_token_index in range(1, len(text_tokenized[0]), neighbours_batch_size):

            batch_size = min(neighbours_batch_size, len(text_tokenized[0]) - batch_start_token_index)
            batch_end_token_index = batch_start_token_index + batch_size
            tensor_embeddings = torch.empty(
                (batch_size, tensor_embed.shape[1], tensor_embed.shape[-1]),
                dtype=tensor_embed.dtype,
                device=search_model_wrapper.device,
            )

            for i_token, target_token_index in enumerate(range(batch_start_token_index, batch_end_token_index)):
                mt = torch.cat(
                    (
                        tensor_embed[:, :target_token_index, :],
                        token_dropout(tensor_embed[:, target_token_index, :]).unsqueeze(dim=0),
                        tensor_embed[:, target_token_index + 1 :, :],
                    ),
                    dim=1,
                )
                tensor_embeddings[i_token] = mt

            with torch.no_grad():
                token_probs = torch.softmax(search_model_wrapper.model(inputs_embeds=tensor_embeddings).logits, dim=2)

            for target_token_index in range(batch_start_token_index, batch_end_token_index):
                target_token = text_tokenized[0, target_token_index]

                original_prob = token_probs[0, target_token_index, target_token]

                top_probabilities, top_candidates = torch.topk(token_probs[:, target_token_index, :], 10, dim=1)

                for cand, prob in zip(top_candidates[0], top_probabilities[0]):
                    if not cand == target_token:

                        alt = torch.cat(
                            (
                                text_tokenized[:, :target_token_index],
                                torch.LongTensor([cand]).unsqueeze(0).to(search_model_wrapper.device),
                                text_tokenized[:, target_token_index + 1 :],
                            ),
                            dim=1,
                        )
                        alt_text = search_model_wrapper.tokenizer.batch_decode(alt, skip_special_tokens=True)[0]
                        candidate_scores[alt_text] = prob / (1 - original_prob)
                        replacements[(target_token_index, cand)] = prob / (1 - original_prob)

        highest_scored_texts.append(nlargest(num_neighbors, candidate_scores, key=candidate_scores.get))  # type: ignore

    return np.array(highest_scored_texts)


def get_dataloader(dataset: MIADataset) -> DataLoader:

    return tqdm(DataLoader(dataset, batch_size=8))  # type: ignore


def get_all_tweets():
    df = pd.read_csv(".cache/tweets.csv", header=None, on_bad_lines="skip", encoding="ISO-8859-1")
    texts = df[5].to_list()[:800000]
    texts = [t for t in texts if len(t) > 65]
    texts = texts[:300000]  # texts[:150] + texts[-150:]
    return Dataset.from_dict({"text": texts})


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--node-id", help="ID of the node (for multi node execution)", type=int)
    parser.add_argument("--total-nodes", help="Total number of nodes (for multi node execution)", type=int, default=5)
    parser.add_argument("--sample", help="Execute the attack on a small sample of data (20 texts)", action="store_true")

    args = parser.parse_args()

    if args.sample:
        args.node_id = 0

    num_neighbors: int = 100
    neighbours_batch_size: int = 25
    token_dropout = torch.nn.Dropout(p=0.7)

    attack_tokenizer = AutoTokenizer.from_pretrained("gpt2")
    attack_tokenizer.pad_token = attack_tokenizer.eos_token
    attack_model = AutoModelForCausalLM.from_pretrained("LucasMagnana/gpt2-tweets")
    attack_model_wrapper = HuggingfaceLanguageModelingWrapper(attack_model, attack_tokenizer)

    search_tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
    search_model = BertForMaskedLM.from_pretrained("bert-base-uncased")
    search_model_wrapper = HuggingfaceLanguageModelingWrapper(search_model, search_tokenizer, mlm=True)

    dataset = get_all_tweets()
    membership = [1] * (len(dataset) // 2) + [0] * (len(dataset) // 2)
    dataset = dataset.add_column(name="membership", column=membership)
    dataset_ids = list(range(len(dataset)))

    if args.sample:
        path_logs: str = ".cache/all_scores_sample.json"
        dataset_ids = dataset_ids[:150] + dataset_ids[-150:]
    else:
        path_logs: str = f".cache/all_scores_{args.node_id}.json"
        # multi program slicing
        dataset_ids = dataset_ids[
            len(dataset_ids)
            // args.total_nodes
            * args.node_id : len(dataset_ids)
            // args.total_nodes
            * (args.node_id + 1)
        ]
    dataset = dataset.select(dataset_ids)
    dataset = dataset.map(preprocess_text, fn_kwargs={"search_model_wrapper": search_model_wrapper}, batched=True)
    dataset = MIADataset(dataset)

    attack = NeighborhoodMIA(
        attack_model_wrapper, generate_neighbors, neighbours_batch_size=neighbours_batch_size, path_logs=path_logs
    )

    scores = attack.compute_mia_score(dataset, get_dataloader)

    if args.sample:
        with open(".cache/decision_scores_sample.json", "w") as file:
            json.dump(scores.tolist(), file, indent=4)
    else:
        with open(f".cache/decision_scores_{args.node_id}.json", "w") as file:
            json.dump(scores.tolist(), file, indent=4)
