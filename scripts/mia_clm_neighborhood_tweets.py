# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

# pylint: disable=redefined-outer-name

from transformers import (
    AutoModelForCausalLM,
    AutoModelForMaskedLM,
    AutoTokenizer,
    BertForMaskedLM,
    BertTokenizer,
    GPT2LMHeadModel,
    GPT2Tokenizer
)
from datasets import Dataset
import torch
from torch.utils.data import DataLoader
import pandas as pd
from tqdm import tqdm
import math
import operator
import argparse
import pickle
import json
import time
from sklearn.metrics import roc_curve, auc
from paname.io.dataset import MIADataset
from paname.signal_extractor.huggingface_language_modeling_signal_extractor import (
    HuggingfaceBatch,
    HuggingfaceLanguageModelingSignalExtractor,
)
from paname.attacks.mia.neighborhood_attack import NeighborhoodMIA
import matplotlib.pyplot as plt
from multiprocessing import Pool


def get_dataloader(
        dataset: MIADataset
    ) -> DataLoader:

        return DataLoader(dataset, batch_size=len(dataset))


def get_all_tweets():
    df = pd.read_csv(".cache/tweets.csv", header=None, on_bad_lines='skip', encoding='ISO-8859-1')
    texts = df[5].to_list()[:800000]
    texts = [t for t in texts if len(t) > 65]
    texts = texts[:300000] #texts[:150] + texts[-150:]
    return Dataset.from_dict({"text": texts})


def proc_main(proc_id):

    attack_tokenizer = AutoTokenizer.from_pretrained('gpt2')
    attack_tokenizer.pad_token = attack_tokenizer.eos_token
    attack_model = AutoModelForCausalLM.from_pretrained('LucasMagnana/gpt2-tweets')
    attack_signal_extractor = HuggingfaceLanguageModelingSignalExtractor(attack_model, attack_tokenizer)

    search_tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
    search_model = BertForMaskedLM.from_pretrained('bert-base-uncased').to('cuda:0')
    search_signal_extractor = HuggingfaceLanguageModelingSignalExtractor(search_model, search_tokenizer, mlm=True)

    dataset = get_all_tweets()
    membership = [1]*(len(dataset)//2) + [0]*(len(dataset)//2)
    dataset = dataset.add_column(name="membership", column=membership)
    dataset_ids = list(range(len(dataset)))

    if args.sample:
        path_logs: str = f'scripts/scores_sample.json'
        dataset_ids = dataset_ids[:10]+ dataset_ids[-10:]
    else:
        path_logs: str = f'.cache/all_scores_{args.prog_id*args.num_proc+proc_id}.json'
        #multi program slicing
        dataset_ids = dataset_ids[len(dataset_ids)//args.total_prog*args.prog_id:len(dataset_ids)//args.total_prog*(args.prog_id+1)]

        #multi process slicing
        batch_size = len(dataset_ids)//args.num_proc+1
        dataset_ids = dataset_ids[proc_id*batch_size:(proc_id+1)*batch_size]

    dataset = MIADataset(dataset.select(dataset_ids))

    attack = NeighborhoodMIA(attack_signal_extractor, search_signal_extractor, 0.7, path_logs=path_logs)

    scores = attack.compute_mia_score(dataset, get_dataloader)

    if args.sample:
        with open(f'scripts/decision_scores.json', 'w') as file:
            json.dump(scores.tolist(), file, indent=4)



if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--prog-id', type=int)
    parser.add_argument('--total-prog', type=int, default=5)
    parser.add_argument('--num-proc', type=int, default=2)
    parser.add_argument("--sample", action="store_true")

    args = parser.parse_args()


    if args.sample:
        args.prog_id = 0
        args.num_proc = 1


if __name__ == '__main__':

    with Pool(args.num_proc) as p:
        p.map(proc_main, [i for i in range(args.num_proc)])
