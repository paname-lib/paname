# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

# pylint: disable=redefined-outer-name

import json
import logging
import logging.config
import pandas as pd
import numpy as np
from tqdm import tqdm
from collections.abc import Callable

from datasets import Dataset, DatasetDict
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorWithPadding,
    PreTrainedModel,
    PreTrainedTokenizer,
    Trainer,
    TrainingArguments,
)

from paname.config import env_config
from paname.io.dataset import MIADataset
from paname.signal_extractor.huggingface_language_modeling_signal_extractor import (
    HuggingfaceBatch,
    HuggingfaceLanguageModelingSignalExtractor,
)


logging.config.dictConfig(json.loads(env_config.logging_conf_str))
logger = logging.getLogger(name="scripts")

MODEL_NAME = "gpt2"


def get_tokenizer_and_model(model_name: str) -> tuple[PreTrainedModel, PreTrainedTokenizer]:
    model = AutoModelForCausalLM.from_pretrained(model_name)
    # preprocessing
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        model.config.pad_token_id = model.config.eos_token_id
    return model, tokenizer




if __name__ == "__main__":

    ########################### USER USE-CASE #############################

    # Text Dataset
    df = pd.read_csv("cache/tweets.csv", header=None, on_bad_lines='skip', encoding='ISO-8859-1')
    texts = df[5].to_list()[:800000]
    texts = [t for t in texts if len(t) > 65][:300000]

    full_dataset = DatasetDict(
        {
            "train": Dataset.from_list([{"text": t} for t in texts[:len(texts)//2]]),  # type: ignore
            "test": Dataset.from_list([{"text": t} for t in texts[len(texts)//2:]]),  # type: ignore
        }
    )

    # Preprocessing
    user_model, user_tokenizer = get_tokenizer_and_model(MODEL_NAME)

     # Instanciate Model Wrapper
    custom_wrapped_model = HuggingfaceLanguageModelingSignalExtractor(user_model, user_tokenizer)


    for data_type in full_dataset:
        batch_perplexity = np.array([0.0])
        for tweet in tqdm(full_dataset[data_type]["text"], total=len(full_dataset[data_type])):
            tokenized_tweet : HuggingfaceBatch = user_tokenizer(tweet, padding = True, truncation = True, max_length = 512, return_tensors='pt')  # type: ignore
            batch_perplexity += custom_wrapped_model.get_perplexity(tokenized_tweet)

        logger.info(f"Perplexity of {MODEL_NAME} on {data_type}: {batch_perplexity/len(full_dataset[data_type])}")  # Perplexity : 16.44431
        print(f"Perplexity of {MODEL_NAME} on {data_type}: {batch_perplexity/len(full_dataset[data_type])}")  # Perplexity : 16.44431
