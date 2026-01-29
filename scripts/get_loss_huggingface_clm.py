# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

# pylint: disable=redefined-outer-name

import json
import logging
import logging.config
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
    training_args = TrainingArguments("output/test-trainer-huggingface-CLM")
    trainer = Trainer(
        model,
        training_args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["test"],
        data_collator=collate_fn,
        processing_class=tokenizer,
    )
    trainer.train()
    return model


if __name__ == "__main__":

    ########################### USER USE-CASE #############################

    # Text Dataset
    user_texts = [x * 40 for x in "abcdefghijklmnopqrstuvwxyz"]
    arrow_dataset_list_of_dict = [{"text": text} for _, text in enumerate(user_texts)]
    full_dataset = Dataset.from_list(arrow_dataset_list_of_dict)

    # Split dataset
    full_dataset = full_dataset.train_test_split(test_size=0.2, seed=42)

    # Preprocessing
    user_model, user_tokenizer = get_tokenizer_and_model(MODEL_NAME)

    # TODO: type
    def tokenize(x, tokenizer: PreTrainedTokenizer):
        result = tokenizer(x["text"], truncation=True, padding="max_length", max_length=128)
        result["labels"] = result["input_ids"].copy()  # type: ignore
        return result

    # Data Collator
    user_collate_fn = DataCollatorWithPadding(tokenizer=user_tokenizer)

    # Model training / fine-tuning
    user_tokenized_datasets = full_dataset.map(tokenize, fn_kwargs={"tokenizer": user_tokenizer}, batched=True)
    user_model = finetune_model(user_model, user_tokenizer, user_tokenized_datasets, user_collate_fn)

    ########################### USER DEFINED : Paname Adapters #############################

    # Instanciate Model Wrapper
    custom_wrapped_model = HuggingfaceLanguageModelingSignalExtractor(user_model, user_tokenizer)

    # Dataset
    train_dataset = full_dataset["train"].map(lambda _: {"membership": 1})
    test_dataset = full_dataset["test"].map(lambda _: {"membership": 0})
    # TODO : only training split for now, as we don't handle DatasetDict in MIADataset
    dataset = MIADataset(train_dataset)

    # Build dataloader from dataset
    def get_dataloader(
        dataset: MIADataset, tokenizer: PreTrainedTokenizer = user_tokenizer, batch_size: int = 4
    ) -> DataLoader:

        arrow_dataset = dataset.huggingface_dataset

        dataset_tokenized = arrow_dataset.map(tokenize, fn_kwargs={"tokenizer": user_tokenizer}, batched=True)
        dataset_tokenized = dataset_tokenized.select_columns(["input_ids", "attention_mask", "labels", "membership"])
        dataset_tokenized = dataset_tokenized.with_format(type="torch")
        data_collator = DataCollatorWithPadding(tokenizer=tokenizer)
        dataloader = DataLoader(dataset_tokenized, batch_size=batch_size, collate_fn=data_collator)  # type: ignore

        return dataloader

    ########################### RUN get_loss #############################

    # Dataloader with Pytorch
    dataloader = get_dataloader(dataset, user_tokenizer)

    # compute loss
    batch: HuggingfaceBatch = next(iter(dataloader))
    batch_loss = custom_wrapped_model.get_loss(batch)

    logger.info("CLM Loss : %s", batch_loss)  # CLM Loss : [0.4453216  0.3571495  0.4530688  0.45431167]
    ###### Compute losses on neighbors of input data #######

    # Build sample neighbor on samples (pre-dataloader & preprocessing)
    def dummy_neighbor(x: dict[str, str]):
        """Non-batchable for now"""
        x["text"] = x["text"] + "aaa"
        return x

    dataset_neighbor = MIADataset(dataset.huggingface_dataset.map(dummy_neighbor, batched=False))
    dataloader_neighbors = get_dataloader(dataset_neighbor)

    # Dataset from neighbor dataset
    batch: HuggingfaceBatch = next(iter(dataloader_neighbors))
    batch_loss = custom_wrapped_model.get_loss(batch)
    logger.info("CLM Loss : %s", batch_loss)  # CLM Loss : [1.151056  1.173507  1.5523473 1.6101043]
