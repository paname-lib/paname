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
import torch
import pandas as pd
from tqdm import tqdm
import math
import operator
from heapq import nlargest
import argparse
import pickle
import json
import time
from sklearn.metrics import roc_curve, auc
from paname.signal_extractor.huggingface_language_modeling_signal_extractor import (
    HuggingfaceBatch,
    HuggingfaceLanguageModelingSignalExtractor,
)
import matplotlib.pyplot as plt
from multiprocessing import Pool



def get_all_tweets():
    df = pd.read_csv(".cache/tweets.csv", header=None, on_bad_lines='skip', encoding='ISO-8859-1')
    texts = df[5].to_list()[:800000]
    texts = [t for t in texts if len(t) > 65]

    return texts[:300000] #texts[:150] + texts[-150:]




def generate_neighbours(search_tokenizer, text, search_model, token_dropout):
    text_tokenized = search_tokenizer(text, padding = True, truncation = True, max_length = 512, return_tensors='pt').input_ids.to('cuda:0')
    original_text = search_tokenizer.batch_decode(text_tokenized)[0]

    candidate_scores = dict()
    replacements = dict()

    for target_token_index in list(range(len(text_tokenized[0,:])))[1:]:

        target_token = text_tokenized[0,target_token_index]
        embeds = search_model.bert.embeddings(text_tokenized)
        embeds = torch.cat((embeds[:,:target_token_index,:], token_dropout(embeds[:,target_token_index,:]).unsqueeze(dim=0), embeds[:,target_token_index+1:,:]), dim=1)
        
        token_probs = torch.softmax(search_model(inputs_embeds=embeds).logits, dim=2)

        original_prob = token_probs[0,target_token_index, target_token]

        top_probabilities, top_candidates = torch.topk(token_probs[:,target_token_index,:], 10, dim=1)

        for cand, prob in zip(top_candidates[0], top_probabilities[0]):
            if not cand == target_token:

                alt = torch.cat((text_tokenized[:,:target_token_index], torch.LongTensor([cand]).unsqueeze(0).to('cuda:0'), text_tokenized[:,target_token_index+1:]), dim=1)
                alt_text = search_tokenizer.batch_decode(alt)[0]
                candidate_scores[alt_text] = prob/(1-original_prob)
                replacements[(target_token_index, cand)] = prob/(1-original_prob)

    
    highest_scored_texts = nlargest(100, candidate_scores, key = candidate_scores.get)



    return highest_scored_texts



def get_logprob(text, attack_wrapper):
    text_tokenized = attack_wrapper.tokenizer(text, padding = True, truncation = True, max_length = 512, return_tensors='pt')
    text_tokenized["labels"] = text_tokenized["input_ids"].detach().clone()  # type: ignore
    logprob = - attack_wrapper.get_loss(text_tokenized).item()

    return logprob



def proc_main(proc_id):

    attack_tokenizer = AutoTokenizer.from_pretrained('gpt2')
    attack_tokenizer.pad_token = attack_tokenizer.eos_token

    attack_model = AutoModelForCausalLM.from_pretrained('LucasMagnana/gpt2-tweets')

    attack_wrapper = HuggingfaceLanguageModelingSignalExtractor(attack_model, attack_tokenizer)

    search_tokenizer = AutoTokenizer.from_pretrained('bert-base-uncased') #BertTokenizer.from_pretrained('bert-base-uncased')
    search_model = BertForMaskedLM.from_pretrained('bert-base-uncased').to('cuda:0')


    token_dropout = torch.nn.Dropout(p=0.7)

    texts = get_all_tweets()

    all_scores = []
    decision_scores_alt = []

    if(args.sample):
        texts = texts[:10] + texts[-10:]
    else:
        texts = texts[len(texts)//5*args.prog_id:len(texts)//5*(args.prog_id+1)]

    batch_size = len(texts)//args.num_proc+1
    

    for text in tqdm(texts[proc_id*batch_size:(proc_id+1)*batch_size]):
        search_model.eval()

        tok_orig = search_tokenizer(text, padding = True, truncation = True, max_length = 512, return_tensors='pt').input_ids.to('cuda:0')
        orig_dec = search_tokenizer.batch_decode(tok_orig, skip_special_tokens=False)[0].replace(" [SEP]", " ").replace("[CLS] ", " ")


        scores = dict()
        original_text_score = get_logprob(text, attack_wrapper)
        scores[f'<original_text>: {orig_dec}'] = original_text_score

        with torch.no_grad():

            neighbours = generate_neighbours(search_tokenizer, text, search_model, token_dropout)

            for n in neighbours:
                n = n.replace(" [SEP]", " ").replace("[CLS] ", " ")
                score =  get_logprob(n, attack_wrapper)
                scores[n] = score
    
        all_scores.append(scores)

    if args.sample:
        decision_scores = []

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

        with open(f'scripts/decision_scores{"_alt" if args.alt else ""}.json', 'w') as file:
            json.dump(decision_scores, file, indent=4)

        with open(f'scripts/scores_sample{"_alt" if args.alt else ""}.json', 'w') as file:
            json.dump(all_scores, file, indent=4)
    else:
        with open(f'.cache/all_scores_{args.prog_id*args.num_proc+proc_id}.pkl', 'wb') as file:
            pickle.dump(all_scores, file)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--prog-id', type=int)
    parser.add_argument('--num-proc', type=int, default=2)
    parser.add_argument("--sample", action="store_true")

    args = parser.parse_args()


    if args.sample:
        args.prog_id = 0
        args.num_proc = 1


if __name__ == '__main__':

    with Pool(args.num_proc) as p:
        p.map(proc_main, [i for i in range(args.num_proc)])
