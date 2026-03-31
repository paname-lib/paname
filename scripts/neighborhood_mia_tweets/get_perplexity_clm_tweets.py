# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

# pylint: disable=redefined-outer-name

import argparse
import json
import logging
import logging.config

import numpy as np
import pandas as pd
from datasets import Dataset, DatasetDict
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BatchEncoding, PreTrainedModel, PreTrainedTokenizer

from paname.config import env_config
from paname.signal_extraction.model_wrappers.huggingface_lm import (
    HuggingfaceLanguageModelingWrapper,
)


def custom_preprocess_batch(batch: BatchEncoding) -> BatchEncoding:
    return batch


def get_tokenizer_and_model(model_name: str) -> tuple[PreTrainedModel, PreTrainedTokenizer]:
    model = AutoModelForCausalLM.from_pretrained(model_name)
    # preprocessing
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        model.config.pad_token_id = model.config.eos_token_id
    return model, tokenizer


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--pre-trained",
        help="Compute the perplexity on the pretrained model instead of the finetuned one",
        action="store_true",
    )

    args = parser.parse_args()

    logging.config.dictConfig(json.loads(env_config.logging_conf_str))
    logger = logging.getLogger(name="scripts")

    if args.pre_trained:
        MODEL_NAME = "gpt2"
    else:
        MODEL_NAME = "LucasMagnana/gpt2-tweets"

    ########################### USER USE-CASE #############################

    # Text Dataset
    df = pd.read_csv(".cache/tweets.csv", header=None, on_bad_lines="skip", encoding="ISO-8859-1")
    texts = df[5].to_list()[:800000]
    texts = [t for t in texts if len(t) > 65][:300000]

    full_dataset = DatasetDict(
        {
            "train": Dataset.from_list([{"text": t} for t in texts[: len(texts) // 2]]),  # type: ignore
            "test": Dataset.from_list([{"text": t} for t in texts[len(texts) // 2 :]]),  # type: ignore
        }
    )

    # Preprocessing
    user_model, user_tokenizer = get_tokenizer_and_model(MODEL_NAME)

    # Instanciate Model Wrapper
    custom_wrapped_model = HuggingfaceLanguageModelingWrapper(
        user_model, user_tokenizer, custom_preprocess_batch=custom_preprocess_batch
    )

    for data_type in ["test"]:  # full_dataset:
        batch_perplexity = np.array([0.0])
        for tweet in tqdm(full_dataset[data_type]["text"], total=len(full_dataset[data_type])):
            tokenized_tweet = user_tokenizer(tweet, padding=True, truncation=True, max_length=512, return_tensors="pt")
            batch_perplexity += custom_wrapped_model.get_perplexity(tokenized_tweet)  # type: ignore

        logger.info(f"Perplexity of {MODEL_NAME} on {data_type}: {batch_perplexity/len(full_dataset[data_type])}")
        print(f"Perplexity of {MODEL_NAME} on {data_type}: {batch_perplexity/len(full_dataset[data_type])}")

        """Perplexity of LucasMagnana/gpt2-tweets on train: [60.53525926]
        Perplexity of LucasMagnana/gpt2-tweets on test: [98.91776069]
        Perplexity of gpt2 on train: [304.58522026]
        Perplexity of gpt2 on test: [302.90724649]"""
