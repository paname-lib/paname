# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

# pylint: disable=redefined-outer-name

from transformers import BertForMaskedLM, BertTokenizer, GPT2LMHeadModel, GPT2Tokenizer, DistilBertForMaskedLM, DistilBertTokenizer, RobertaForMaskedLM, RobertaTokenizer
import torch
import pandas as pd
from tqdm import tqdm
import math
import operator
from heapq import nlargest
import argparse
import pickle
import time
from sklearn.metrics import roc_curve, auc
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser()
parser.add_argument('--model', type=str, choices=['bert', 'distilbert', 'roberta'], default='bert')
parser.add_argument('--dataset', type=str, choices=['news', 'twitter', 'wiki'], default='twitter')
parser.add_argument("--alt", action="store_true")

args = parser.parse_args()

decision_scores = []
num_proc = 2
num_prog = 5

full_all_scores = []

for i in range(num_proc*num_prog):
    with open(f'.cache/all_scores_{args.dataset}_{args.model}_{i}{"_alt" if args.alt else ""}.pkl', 'rb') as file:
        all_scores = pickle.load(file)


    full_all_scores += all_scores

    for scores in tqdm(all_scores):
        original_score = None
        sum_neigh_scores = 0
        for text in scores:
            if("<original_text>" in text):
                original_score = scores[text]
            else:
                if(args.alt):
                    sum_neigh_scores += scores[text][0]
                else:
                    sum_neigh_scores += scores[text]


        decision_scores.append(original_score - sum_neigh_scores/(len(scores)-1))
        

print(len(full_all_scores))
with open(f'.cache/all_scores_{args.dataset}_{args.model}_full{"_alt" if args.alt else ""}.pkl', 'wb') as file:
    pickle.dump(full_all_scores, file)

membership = [1]*(len(decision_scores)//2) + [0]*(len(decision_scores)//2)
print(len(membership))
plt.figure(figsize=(8, 6))

fpr, tpr, _ = roc_curve(membership, decision_scores)
roc_auc = auc(fpr, tpr)
plt.plot(fpr, tpr, label=f"classic (AUC = {roc_auc:.3f})")

# Add random (chance) curve
plt.plot([0, 1], [0, 1], linestyle='--', color='black', label='Random', linewidth=1.5)

plt.xticks(fontsize=16)
plt.yticks(fontsize=16)
plt.legend(title="Type", loc='lower right', fontsize=16, title_fontsize=20)

plt.xlabel("False Positive Rate", fontsize=24)
plt.ylabel("True Positive Rate", fontsize=24)

plt.xscale('log')
plt.yscale('log')
plt.grid(True)
plt.tight_layout()
plt.savefig(f'scripts/roc{"_alt" if args.alt else ""}.png')
