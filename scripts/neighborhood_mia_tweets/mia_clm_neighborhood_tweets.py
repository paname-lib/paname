# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

# pylint: disable=redefined-outer-name

import argparse
import json

import pandas as pd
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
from paname.utils.neighbors import NeighborGenerator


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

    neighbor_generator = NeighborGenerator(search_model_wrapper, token_dropout=0.7, neighbors_batch_size=25)

    attack = NeighborhoodMIA(attack_model_wrapper, neighbor_generator, neighbors_batch_size=25, path_logs=path_logs)

    scores = attack.compute_mia_score(dataset, get_dataloader)

    if args.sample:
        with open(".cache/decision_scores_sample.json", "w") as file:
            json.dump(scores.tolist(), file, indent=4)
    else:
        with open(f".cache/decision_scores_{args.node_id}.json", "w") as file:
            json.dump(scores.tolist(), file, indent=4)
