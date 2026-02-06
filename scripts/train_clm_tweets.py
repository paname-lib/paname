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
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        model.config.pad_token_id = model.config.eos_token_id
    return model, tokenizer


def finetune_model(
    model: PreTrainedModel, tokenizer: PreTrainedTokenizer, dataset: DatasetDict, collate_fn: Callable
) -> PreTrainedModel:
    """
    See:
      - https://huggingface.co/learn/llm-course/chapter3/3
      - https://huggingface.co/learn/llm-course/chapter3/4
    """
    training_args = TrainingArguments(
        "output/test-trainer-huggingface-CLM",
        save_steps=5600,
    )

    trainer = Trainer(
        model,
        training_args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["test"],
        data_collator=collate_fn,
        processing_class=tokenizer,

    )
    trainer.train()
    model.save_pretrained(f"scripts/gpt2-tweets")  
    print(f"SAVED MODEL scripts/gpt2-tweets")
    model.push_to_hub("gpt2-tweets")
    return model


if __name__ == "__main__":

    ########################### USER USE-CASE #############################

    # Text Dataset
    df = pd.read_csv("scripts/tweets.csv", header=None, on_bad_lines='skip', encoding='ISO-8859-1')
    texts = df[5].to_list()[:800000]
    texts = [t for t in texts if len(t) > 65][:300000]
    print("length", len(texts))
    print(texts[:10])

    full_dataset = DatasetDict(
        {
            "train": Dataset.from_list([{"text": t} for t in texts[:150000]]),  # type: ignore
            "test": Dataset.from_list([{"text": t} for t in texts[150000:]]),  # type: ignore
        }
    )

    # Preprocessing
    user_model, user_tokenizer = get_tokenizer_and_model(MODEL_NAME)

    # TODO: type
    def tokenize(x, tokenizer: PreTrainedTokenizer):
        result = tokenizer(x["text"], padding = True, truncation = True, max_length = 512, return_tensors='pt')
        result["labels"] = result["input_ids"].copy()  # type: ignore
        return result

    # Data Collator
    user_collate_fn = DataCollatorWithPadding(tokenizer=user_tokenizer)

    # Model training / fine-tuning
    user_tokenized_datasets = full_dataset.map(tokenize, fn_kwargs={"tokenizer": user_tokenizer}, batched=True)
    #user_model = finetune_model(user_model, user_tokenizer, user_tokenized_datasets, user_collate_fn)