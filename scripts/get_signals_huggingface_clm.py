# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

# pylint: disable=redefined-outer-name

import json
import logging
import logging.config
from collections.abc import Callable, Sequence
from typing import TypedDict

import torch
import torch.nn as nn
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


BatchLoss = Sequence[float]
BatchPred = torch.Tensor


class HFTextBatch(TypedDict):
    input_ids: torch.Tensor
    labels: torch.Tensor
    attention_mask: torch.Tensor
    membership: list[bool]


class CLMEstimator(LossEstimator, BaseEstimator):
    def __init__(self, model: PreTrainedModel) -> None:
        self.model = model
        self.model.eval()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)  # type: ignore

    def get_loss(self, batch: HFTextBatch) -> BatchLoss:

        x = batch.get("input_ids").to(self.device)
        y = batch.get("labels").to(self.device)
        attention_mask = batch.get("attention_mask").to(self.device)

        # forward pass
        output = self.model(input_ids=x, attention_mask=attention_mask)
        y_hat = output["logits"]
        # loss computation #TODO in wrapper attributes ?
        loss_fn = nn.CrossEntropyLoss(reduction="none")
        # Shift for causal prediction setup
        shift_logits = y_hat[..., :-1, :].contiguous()
        shift_labels = y[..., 1:].contiguous()

        losses = []
        for i in range(x.size(0)):
            loss_sample = loss_fn(shift_logits[i], shift_labels[i])
            losses.append(loss_sample.mean().detach().item())

        return losses

    def get_prediction(self, batch: HFTextBatch, parameters: dict = {}) -> BatchPred:
        # TODO : better typing for parameters?
        x = batch.get("input_ids")
        attention_mask = batch.get("attention_mask")

        # do we want to return the input + generation or only the output?
        # currently returns input (prompt) + generation
        # TODO : not sure why it currently outputs a typing error: "Object of type "Tensor" is not callable"
        generated_ids = self.model.generate(input_ids=x, attention_mask=attention_mask, **parameters)  # type: ignore
        return generated_ids

    def get_prediction(self, batch: HFTextBatch, parameters: dict = {}) -> BatchPred:
        # TODO : better typing for parameters?
        x = batch.get("input_ids")
        attention_mask = batch.get("attention_mask")

        # do we want to return the input + generation or only the output?
        # currently returns input (prompt) + generation
        # TODO : not sure why it currently outputs a typing error: "Object of type "Tensor" is not callable"
        generated_ids = self.model.generate(input_ids=x, attention_mask=attention_mask, **parameters)  # type: ignore
        return generated_ids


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
        return result

    # Data Collator
    user_collate_fn = DataCollatorWithPadding(tokenizer=user_tokenizer)

    # Model training / fine-tuning
    user_tokenized_datasets = full_dataset.map(tokenize, fn_kwargs={"tokenizer": user_tokenizer}, batched=True)
    user_model = finetune_model(user_model, user_tokenizer, user_tokenized_datasets, user_collate_fn)

    ########################### USER DEFINED : Paname Adapters #############################

    # Instanciate Model Wrapper
    custom_wrapped_model = CLMEstimator(user_model)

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
        dataset_tokenized = dataset_tokenized.select_columns(["input_ids", "attention_mask", "membership"])
        dataset_tokenized = dataset_tokenized.with_format(type="torch")
        data_collator = DataCollatorWithPadding(tokenizer=tokenizer)
        dataloader = DataLoader(dataset_tokenized, batch_size=batch_size, collate_fn=data_collator)  # type: ignore

        return dataloader

    ########################### RUN get_loss #############################

    # Dataloader with Pytorch
    dataloader = get_dataloader(dataset, user_tokenizer)

    # Loss computation only runs on LossEstimator
    def compute_loss(custom_wrapped_model: LossEstimator, batch: HFTextBatch):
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
        x["text"] = x["text"] + "aaa"
        return x

    dataset_neighbor = MIADataset(dataset.huggingface_dataset.map(dummy_neighbor, batched=False))
    dataloader_neighbors = get_dataloader(dataset_neighbor)

    # Dataset from neighbor dataset
    batch: HFTextBatch = next(iter(dataloader_neighbors))
    batch_loss = custom_wrapped_model.get_loss(batch)
    logger.info("Loss : %s", batch_loss)
