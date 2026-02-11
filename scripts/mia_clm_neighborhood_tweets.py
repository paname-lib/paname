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
import json
import time
from sklearn.metrics import roc_curve, auc
import matplotlib.pyplot as plt
from multiprocessing import Pool


def get_all_texts(file):
    df = pd.read_csv(file, header=None)
    texts = df[2].to_list()
    texts = [t.replace("\\", " ") for t in texts]
    print(texts[:10])

    return texts



def get_all_tweets():
    df = pd.read_csv(".cache/tweets.csv", header=None, on_bad_lines='skip', encoding='ISO-8859-1')
    texts = df[5].to_list()[:800000]
    texts = [t for t in texts if len(t) > 65]

    return texts[:300000] #texts[:150] + texts[-150:]


def get_all_texts_wikitext(split = "train"):

    with open('wikitext.txt') as f:
        sentences = f.readlines()

    if split == "train":
        sentences = sentences[:100000]

    elif split == "test":
        sentences = sentences[100000:200000]
    
    elif split == "alt":
        sentences = sentences[200000:300000]

    sentences = [s for s in sentences if len(s) > 25][:5000]

    return sentences




def generate_neighbours_alt(search_tokenizer, text, search_model, token_dropout, num_word_changes=1):
    text_tokenized = search_tokenizer(text, padding = True, truncation = True, max_length = 512, return_tensors='pt').input_ids.to('cuda:0')
    original_text = search_tokenizer.batch_decode(text_tokenized)[0]

    candidate_scores = dict()
    replacements = dict()

    for target_token_index in list(range(len(text_tokenized[0,:])))[1:]:

        target_token = text_tokenized[0,target_token_index]
        if args.model == 'bert':
            embeds = search_model.bert.embeddings(text_tokenized)
        elif args.model == 'distilbert':
            embeds = search_model.distilbert.embeddings(text_tokenized)
        elif args.model == 'roberta':
            embeds = search_model.roberta.embeddings(text_tokenized)
            
        embeds = torch.cat((embeds[:,:target_token_index,:], token_dropout(embeds[:,target_token_index,:]).unsqueeze(dim=0), embeds[:,target_token_index+1:,:]), dim=1)
        
        token_probs = torch.softmax(search_model(inputs_embeds=embeds).logits, dim=2)

        original_prob = token_probs[0,target_token_index, target_token]

        top_probabilities, top_candidates = torch.topk(token_probs[:,target_token_index,:], 6, dim=1)

        for cand, prob in zip(top_candidates[0], top_probabilities[0]):
            if not cand == target_token:

                #alt = torch.cat((text_tokenized[:,:target_token_index], torch.LongTensor([cand]).unsqueeze(0).to('cuda:0'), text_tokenized[:,target_token_index+1:]), dim=1)
                #alt_text = search_tokenizer.batch_decode(alt)[0]
                if original_prob.item() == 1:
                    print("probability is one!")
                    replacements[(target_token_index, cand)] = prob.item()/(1-0.9)
                else:
                    replacements[(target_token_index, cand)] = prob.item()/(1-original_prob.item())

    
    #highest_scored_texts = max(candidate_scores.iteritems(), key=operator.itemgetter(1))[:100]
    highest_scored_texts = nlargest(100, candidate_scores, key = candidate_scores.get)

    replacement_keys = nlargest(50, replacements, key=replacements.get)
    replacements_new = dict()
    for rk in replacement_keys:
        replacements_new[rk] = replacements[rk]
    
    replacements = replacements_new
    #print("got highest scored single texts, will now collect doubles")

    highest_scored = nlargest(100, replacements, key=replacements.get)


    texts = []
    for single in highest_scored:
        alt = text_tokenized
        target_token_index, cand = single
        alt = torch.cat((alt[:,:target_token_index], torch.LongTensor([cand]).unsqueeze(0).to('cuda:0'), alt[:,target_token_index+1:]), dim=1)
        alt_text = search_tokenizer.batch_decode(alt)[0]
        texts.append((alt_text, replacements[single]))


    return texts




def generate_neighbours(search_tokenizer, text, search_model, token_dropout, num_word_changes=1):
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



def get_logprob(text, attack_tokenizer, attack_model):
    text_tokenized = attack_tokenizer(text, padding = True, truncation = True, max_length = 512, return_tensors='pt').input_ids.to('cuda:0')
    logprob = - attack_model(text_tokenized, labels=text_tokenized).loss.item()

    return logprob




def get_logprob_batch(text, attack_tokenizer, attack_model):
    text_tokenized = attack_tokenizer(text, padding = True, truncation = True, max_length = 512, return_tensors='pt').input_ids.to('cuda:0')

    ce_loss = torch.nn.CrossEntropyLoss(reduction="none", ignore_index=attack_tokenizer.pad_token_id)
    logits = attack_model(text_tokenized, labels=text_tokenized).logits[:,:-1,:].transpose(1,2)
    manual_logprob = - ce_loss(logits, text_tokenized[:,1:])
    mask = manual_logprob!=0
    manual_logprob_means = (manual_logprob*mask).sum(dim=1)/mask.sum(dim=1)


    return manual_logprob_means.tolist()

def proc_main(proc_id):

    attack_tokenizer = GPT2Tokenizer.from_pretrained('gpt2')
    attack_tokenizer.pad_token = attack_tokenizer.eos_token

    if args.dataset == 'twitter':
        attack_model = GPT2LMHeadModel.from_pretrained('LucasMagnana/gpt2-tweets')
    elif args.dataset == 'news':
        attack_model = GPT2LMHeadModel.from_pretrained('<path_to_attack_model_news>')
    elif args.dataset == 'wiki':
        attack_model = GPT2LMHeadModel.from_pretrained('<path_to_attack_model_wiki>')

    attack_model = attack_model.to('cuda:0')

    if args.model == 'bert':
        search_tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
        search_model = BertForMaskedLM.from_pretrained('bert-base-uncased')

    elif args.model == 'distilbert':
        search_tokenizer = DistilBertTokenizer.from_pretrained('distilbert-base-uncased')
        search_model = DistilBertForMaskedLM.from_pretrained('distilbert-base-uncased')

    elif args.model == 'roberta':
        search_tokenizer = RobertaTokenizer.from_pretrained('roberta-base')
        search_model = RobertaForMaskedLM.from_pretrained('roberta-base')

    #print(search_model)

    search_model = search_model.to('cuda:0')

    token_dropout = torch.nn.Dropout(p=0.7)

    if args.dataset == 'twitter':
        texts = get_all_tweets()
    elif args.dataset == 'news':
        texts = get_all_texts('news.csv')
    elif args.dataset == 'wiki':
        texts = get_all_texts_wikitext("train")[1200:1800]+get_all_texts_wikitext("alt")[1200:1800]

    all_scores = []
    decision_scores_alt = []

    if(args.sample):
        texts = texts[:10] + texts[-10:]
    else:
        texts = texts[len(texts)//5*args.prog_id:len(texts)//5*(args.prog_id+1)]

    batch_size = len(texts)//args.num_proc+1
    

    for text in tqdm(texts[proc_id*batch_size:(proc_id+1)*batch_size]):
        attack_model.eval()
        search_model.eval()

        tok_orig = search_tokenizer(text, padding = True, truncation = True, max_length = 512, return_tensors='pt').input_ids.to('cuda:0')
        orig_dec = search_tokenizer.batch_decode(tok_orig)[0].replace(" [SEP]", " ").replace("[CLS] ", " ")


        scores = dict()
        original_text_score = get_logprob(text, attack_tokenizer, attack_model)
        scores[f'<original_text>: {orig_dec}'] = original_text_score

        with torch.no_grad():

            if(args.alt):
                neighbours = generate_neighbours_alt(search_tokenizer, text, search_model, token_dropout)
            else:
                neighbours = generate_neighbours(search_tokenizer, text, search_model, token_dropout)

            for n in neighbours:
                if(args.alt):
                    score = get_logprob_batch([n[0].replace(" [SEP]", " ").replace("[CLS] ", " ")], attack_tokenizer, attack_model)
                else:
                    n = n.replace(" [SEP]", " ").replace("[CLS] ", " ")
                    score =  get_logprob(n, attack_tokenizer, attack_model)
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
        with open(f'.cache/all_scores_{args.dataset}_{args.model}_{args.prog_id*args.num_proc+proc_id}{"_alt" if args.alt else ""}.pkl', 'wb') as file:
            pickle.dump(all_scores, file)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--prog-id', type=int)
    parser.add_argument('--num-proc', type=int, default=2)
    parser.add_argument('--model', type=str, choices=['bert', 'distilbert', 'roberta'], default='bert')
    parser.add_argument('--dataset', type=str, choices=['news', 'twitter', 'wiki'], default='twitter')
    parser.add_argument("--alt", action="store_true")
    parser.add_argument("--sample", action="store_true")

    args = parser.parse_args()


    if args.sample:
        args.prog_id = 0
        args.num_proc = 1


if __name__ == '__main__':

    with Pool(args.num_proc) as p:
        p.map(proc_main, [i for i in range(args.num_proc)])
