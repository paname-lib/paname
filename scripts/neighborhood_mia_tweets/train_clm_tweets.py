# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

# pylint: disable=redefined-outer-name

import argparse
import json
import logging
import logging.config
import math
from collections.abc import Callable

import pandas as pd
from datasets import Dataset, DatasetDict
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BatchEncoding,
    DataCollatorWithPadding,
    PreTrainedModel,
    PreTrainedTokenizer,
    Trainer,
    TrainingArguments,
)

from paname.config import env_config
from paname.signal_extraction.model_wrappers.huggingface_lm import (
    HuggingfaceBatch,
)


logging.config.dictConfig(json.loads(env_config.logging_conf_str))
logger = logging.getLogger(name="scripts")

MODEL_NAME = "gpt2"


def custom_preprocess_batch(batch: HuggingfaceBatch) -> BatchEncoding:
    texts = batch["text"]
    if not isinstance(texts, list):
        texts = list(texts)  # useful when a Dataset is used as batch
    result = user_tokenizer(
        texts, truncation=False, padding="longest", max_length=user_tokenizer.model_max_length, return_tensors="pt"
    )
    return result


def get_tokenizer_and_model(model_name: str) -> tuple[PreTrainedModel, PreTrainedTokenizer]:
    model = AutoModelForCausalLM.from_pretrained(model_name)
    # preprocessing
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        model.config.pad_token_id = model.config.eos_token_id
    return model, tokenizer


def finetune_model(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    dataset: DatasetDict,
    collate_fn: Callable,
    output_model_name: str,
) -> PreTrainedModel:
    """
    See:
      - https://huggingface.co/learn/llm-course/chapter3/3
      - https://huggingface.co/learn/llm-course/chapter3/4
    """
    training_args = TrainingArguments(
        "output/test-trainer-huggingface-CLM",
        num_train_epochs=8,
        save_total_limit=1,
    )

    trainer = Trainer(
        model,
        training_args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["test"],
        data_collator=collate_fn,
        processing_class=tokenizer,
    )
    eval_results = trainer.evaluate()
    print(f">>> Perplexity before training: {math.exp(eval_results['eval_loss']):.2f}")
    trainer.train()
    eval_results = trainer.evaluate()
    print(f">>> Perplexity after training: {math.exp(eval_results['eval_loss']):.2f}")
    model.push_to_hub(output_model_name)  # type: ignore
    return model


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", help="Train the model on a small sample of data (300 texts)", action="store_true")
    args = parser.parse_args()

    ########################### USER USE-CASE #############################

    # Text Dataset
    df = pd.read_csv(".cache/tweets.csv", header=None, on_bad_lines="skip", encoding="ISO-8859-1")
    texts = df[5].to_list()[:800000]
    texts = [t for t in texts if len(t) > 65][:300000]

    output_model_name = "gpt2-tweets"

    if args.sample:
        output_model_name += "-sample"
        dataset = DatasetDict(
            {
                "train": Dataset.from_list([{"text": t} for t in texts[:150]]),  # type: ignore
                "test": Dataset.from_list([{"text": t} for t in texts[-150:]]),  # type: ignore
            }
        )
    else:
        dataset = DatasetDict(
            {
                "train": Dataset.from_list([{"text": t} for t in texts[:150000]]),  # type: ignore
                "test": Dataset.from_list([{"text": t} for t in texts[150000:]]),  # type: ignore
            }
        )

    # Preprocessing
    user_model, user_tokenizer = get_tokenizer_and_model(MODEL_NAME)

    # TODO: type
    def tokenize(x, tokenizer: PreTrainedTokenizer):
        result = tokenizer(x["text"], padding="max_length", truncation=True, max_length=512, return_tensors="pt")
        result["labels"] = result["input_ids"].detach().clone()  # type: ignore
        return result

    # Data Collator
    user_collate_fn = DataCollatorWithPadding(tokenizer=user_tokenizer, return_tensors="pt")

    # Model training / fine-tuning
    user_tokenized_datasets = dataset.map(tokenize, fn_kwargs={"tokenizer": user_tokenizer}, batched=True)
    user_model = finetune_model(user_model, user_tokenizer, user_tokenized_datasets, user_collate_fn, output_model_name)
