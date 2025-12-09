# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

# pylint: disable=redefined-outer-name

import json
import logging
import logging.config
from collections.abc import Sequence
from typing import Any, TypedDict, Union

import numpy as np
import torch
import torch.nn as nn
from datasets import Dataset
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer, DataCollatorWithPadding, Trainer, TrainingArguments

from paname.config import env_config
from paname.estimator.base import LossEstimator


logging.config.dictConfig(json.loads(env_config.logging_conf_str))
logger = logging.getLogger(name="scripts")

MODEL_NAME = "gpt2"


def get_tokenizer_and_model(model_name):

    model = AutoModelForCausalLM.from_pretrained(model_name)

    # Preprocessing
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        model.config.pad_token_id = model.config.eos_token_id
    return model, tokenizer


def finetune_target_model(model, tokenizer, tokenized_datasets, collate_fn):  # TODO this is not a dataloader !!!
    """
    See :
      - https://huggingface.co/learn/llm-course/chapter3/3
      - https://huggingface.co/learn/llm-course/chapter3/4
    """

    # Specific to training

    # Train
    training_args = TrainingArguments("output/test-trainer-huggingface-CLM")
    trainer = Trainer(
        model,
        training_args,
        train_dataset=tokenized_datasets,
        eval_dataset=tokenized_datasets,  # TODO should be an eval dataset and not the same
        data_collator=collate_fn,
        processing_class=tokenizer,
    )
    trainer.train()

    return model


TorchBatchLossT = Sequence[float]


class HFTextBatchT(TypedDict):
    input_ids: torch.Tensor
    labels: Union[np.ndarray, torch.Tensor]
    attention_mask: torch.Tensor


class HuggingfaceCLMCustom(LossEstimator):
    def __init__(self, model) -> None:
        self.model = model

    def get_loss(self, batch: HFTextBatchT) -> TorchBatchLossT:
        """General interface : should be as agnostic as possible to be called by attack indifferently."""

        x = batch.get("input_ids")
        y = batch.get("labels")
        attention_mask = batch.get("attention_mask")

        output = self.model(input_ids=x, attention_mask=attention_mask)
        y_hat = output["logits"]

        loss_fn = nn.CrossEntropyLoss()
        # TODO take into account the attention mask
        losses = [
            loss_fn(y_hat_sample[:-1, :], y_sample[1:]).detach().item() for y_hat_sample, y_sample in zip(y_hat, y)
        ]

        return list(np.array(losses))


if __name__ == "__main__":

    ########################### USER USE-CASE #############################

    # Text Dataset
    user_texts = [x * 40 for x in "abcdefghijklmnopqrstuvwxyz"]
    arrow_dataset_list_of_dict = [{"text": text} for _, text in enumerate(user_texts)]
    arrow_dataset = Dataset.from_list(arrow_dataset_list_of_dict)

    # Preprocessing
    user_model, user_tokenizer = get_tokenizer_and_model(MODEL_NAME)

    def tokenize_function(x, tokenizer):
        result = tokenizer(x["text"], truncation=True, padding="max_length", max_length=128)
        result["labels"] = result["input_ids"].copy()
        return result

    user_tokenize_function = lambda x: tokenize_function(x, user_tokenizer)

    # Data Collator
    user_collate_fn = DataCollatorWithPadding(tokenizer=user_tokenizer)

    # Model training / fine-tuning
    user_tokenized_datasets = arrow_dataset.map(user_tokenize_function, batched=True)
    user_model = finetune_target_model(user_model, user_tokenizer, user_tokenized_datasets, user_collate_fn)

    ########################### USER DEFINED : Paname Adapters #############################

    # Instanciate Model Wrapper
    custom_wrapped_model = HuggingfaceCLMCustom(user_model)

    # Dataset already defined

    # (Optional) Add the membership information
    arrow_dataset = arrow_dataset.map(lambda sample: {"member": 1})

    # Build dataloader from dataset
    def get_dataloader_huggingface_text_dataset(dataset, tokenizer, user_tokenize_function, batch_size=4):
        user_tokenize_function = lambda x: tokenize_function(x, user_tokenizer)
        user_tokenized_datasets = dataset.map(user_tokenize_function, batched=True)
        torch_dataset = user_tokenized_datasets.select_columns(["input_ids", "attention_mask", "labels"])
        torch_dataset = torch_dataset.with_format(type="torch")
        data_collator = DataCollatorWithPadding(tokenizer=tokenizer)
        # TODO type that the batches are HFTextBatchT ??
        return DataLoader(torch_dataset, batch_size=batch_size, collate_fn=data_collator)  # type: ignore

    ########################### RUN get_loss #############################

    # Dataloader with Pytorch
    dataloader = get_dataloader_huggingface_text_dataset(arrow_dataset, user_tokenizer, user_tokenize_function)

    # Loss computation only runs on LossEstimator
    def compute_loss(
        loss_estimator: LossEstimator, batch: Any
    ):  # TODO is batch typed here with e.g. an abstract class ?
        return loss_estimator.get_loss(batch)

    # compute loss
    first_batch: HFTextBatchT = next(iter(dataloader))
    first_batch_loss = compute_loss(custom_wrapped_model, first_batch)
    logger.info("Loss : %s", first_batch_loss)

    ###### Compute losses on neighboors of input data #######

    # Build sample neighboor on samples (pre-dataloader & preprocessing)
    def build_dummy_neighboor_text(x: dict[str, str]):
        """Non-batchable for now"""
        x["text"] = "aaa" + x["text"]
        return x

    neighboor_dataset_text = arrow_dataset.map(build_dummy_neighboor_text, batched=False)
    dataloader_neighboors = get_dataloader_huggingface_text_dataset(
        neighboor_dataset_text, user_tokenizer, user_tokenize_function
    )

    # Dataset from neighboor dataset
    first_batch: HFTextBatchT = next(iter(dataloader_neighboors))
    first_batch_loss = compute_loss(custom_wrapped_model, first_batch)
    logger.info("Loss : %s", first_batch_loss)
