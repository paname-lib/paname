# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

# pylint: disable=redefined-outer-name

import json
import logging
import logging.config
from collections.abc import Callable, Sequence
from typing import Any, TypedDict

import numpy as np
import torch
import torch.nn as nn
from datasets import Dataset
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
from paname.estimator.base import BaseEstimator, LossEstimator
from paname.io.dataset import MIADataset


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
    model: PreTrainedModel, tokenizer: PreTrainedTokenizer, train_dataset: Dataset, collate_fn: Callable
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
        train_dataset=train_dataset,
        eval_dataset=train_dataset,  # TODO: should be an eval dataset
        data_collator=collate_fn,
        processing_class=tokenizer,
    )
    trainer.train()
    return model


BatchLoss = Sequence[float]
BatchBase = Sequence[float]


class HFTextBatch(TypedDict):
    input_ids: torch.Tensor
    labels: torch.Tensor
    attention_mask: torch.Tensor


class CLMEstimator(LossEstimator, BaseEstimator):
    def __init__(self, model: PreTrainedModel) -> None:
        self.model = model
        self.model.eval()

    def get_loss(self, batch: HFTextBatch) -> BatchLoss:
        x = batch.get("input_ids")
        y = batch.get("labels")
        attention_mask = batch.get("attention_mask")
        # forward pass
        output = self.model(input_ids=x, attention_mask=attention_mask)
        y_hat = output["logits"]
        # loss computation
        loss_fn = nn.CrossEntropyLoss()
        losses = [
            loss_fn(y_hat_sample[:-1, :], y_sample[1:]).detach().item() for y_hat_sample, y_sample in zip(y_hat, y)
        ]
        return list(np.array(losses))

    def get_prediction(self, batch: HFTextBatch, parameters: dict = {}) -> BatchBase:
        # TODO : better typing for parameters?
        # hotfix as current batch don't match the HFTextBatch
        batch = {i: batch[i] for i in batch if i != "membership"}  # type: ignore

        # do we want to return the input + generation or only the output?
        # currently returns input (prompt) + generation
        # not sure why it currently outputs a typing error: "Object of type "Tensor" is not callable"
        generated_ids = self.model.generate(**batch, **parameters)  # type: ignore
        return generated_ids


if __name__ == "__main__":

    ########################### USER USE-CASE #############################

    # Text Dataset
    user_texts = [x * 40 for x in "abcdefghijklmnopqrstuvwxyz"]
    user_texts = ["Hi, I'm Paul, and I'm going to teach you"]
    arrow_dataset_list_of_dict = [{"text": text} for _, text in enumerate(user_texts)]
    arrow_dataset = Dataset.from_list(arrow_dataset_list_of_dict)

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
    user_tokenized_datasets = arrow_dataset.map(tokenize, fn_kwargs={"tokenizer": user_tokenizer}, batched=True)
    user_model = finetune_model(user_model, user_tokenizer, user_tokenized_datasets, user_collate_fn)

    ########################### USER DEFINED : Paname Adapters #############################

    # Instanciate Model Wrapper
    custom_wrapped_model = CLMEstimator(user_model)

    # Add the membership information and build the MIADataset
    arrow_dataset = arrow_dataset.map(lambda sample: {"membership": 1})
    dataset = MIADataset(arrow_dataset)

    # Build dataloader from dataset
    def get_dataloader(
        dataset: MIADataset, tokenizer: PreTrainedTokenizer = user_tokenizer, batch_size: int = 4
    ) -> DataLoader:

        arrow_dataset = dataset.huggingface_dataset

        dataset_tokenized = arrow_dataset.map(tokenize, fn_kwargs={"tokenizer": user_tokenizer}, batched=True)
        dataset_tokenized = dataset_tokenized.select_columns(["input_ids", "attention_mask", "labels", "membership"])
        dataset_tokenized = dataset_tokenized.with_format(type="torch")
        data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

        # TODO type that the batches are HFTextBatchT ??
        dataloader = DataLoader(dataset_tokenized, batch_size=batch_size, collate_fn=data_collator)  # type: ignore

        return dataloader

    ########################### RUN get_loss #############################

    # Dataloader with Pytorch
    dataloader = get_dataloader(dataset, user_tokenizer)

    # Loss computation only runs on LossEstimator
    def compute_loss(
        custom_wrapped_model: LossEstimator, batch: Any
    ):  # TODO is batch typed here with e.g. an abstract class ?
        return custom_wrapped_model.get_loss(batch)

    # compute loss
    batch: HFTextBatch = next(iter(dataloader))
    batch_loss = custom_wrapped_model.get_loss(batch)
    logger.info("Loss : %s", batch_loss)

    # Prediction computation
    def compute_prediction(pred_estimator: BaseEstimator, batch: Any, parameters: dict):
        return pred_estimator.get_prediction(batch)

    # compute prediction with example parameter
    parameters = {"temperature": 0.5}
    first_batch_prediction = compute_prediction(custom_wrapped_model, batch, parameters)
    logger.info(f"Prediction : {first_batch_prediction}")

    ###### Compute losses on neighbors of input data #######

    # Build sample neighbor on samples (pre-dataloader & preprocessing)
    def dummy_neighbor(x: dict[str, str]):
        """Non-batchable for now"""
        x["text"] = "aaa" + x["text"]
        return x

    dataset_neighbor = MIADataset(dataset.huggingface_dataset.map(dummy_neighbor, batched=False))
    dataloader_neighbors = get_dataloader(dataset_neighbor)

    # Dataset from neighbor dataset
    batch: HFTextBatch = next(iter(dataloader_neighbors))
    batch_loss = custom_wrapped_model.get_loss(batch)
    logger.info("Loss : %s", batch_loss)
