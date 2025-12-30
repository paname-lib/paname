# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

# pylint: disable=redefined-outer-name

import json
import logging
import logging.config
from collections.abc import Sequence
from typing import Callable, TypedDict

import numpy as np
import torch
import torch.nn as nn
from datasets import DatasetDict, load_dataset
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForMaskedLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    PreTrainedModel,
    PreTrainedTokenizer,
    Trainer,
    TrainingArguments,
)

from paname.config import env_config
from paname.estimator.base import LossEstimator
from paname.io.dataset import MIADataset


logging.config.dictConfig(json.loads(env_config.logging_conf_str))
logger = logging.getLogger(name="scripts")

MODEL_NAME = "bert-base-cased"


def get_tokenizer_and_model(model_name: str) -> tuple[PreTrainedModel, PreTrainedTokenizer]:
    model = AutoModelForMaskedLM.from_pretrained(model_name)
    # preprocessing
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    return model, tokenizer


def finetune_model(
    model: PreTrainedModel, tokenizer: PreTrainedTokenizer, dataset: DatasetDict, collate_fn: Callable
) -> PreTrainedModel:
    """
    See:
      - https://huggingface.co/learn/llm-course/chapter7/3
      - https://huggingface.co/docs/transformers/tasks/masked_language_modeling
    """
    training_args = TrainingArguments("output/test-trainer-huggingface-MLM")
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


class HFTextBatch(TypedDict):
    input_ids: torch.Tensor
    labels: torch.Tensor
    attention_mask: torch.Tensor


class MLMLossEstimator(LossEstimator):

    def __init__(self, model: PreTrainedModel) -> None:
        self.model = model
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)  # type: ignore

        # TODO : pyright confusion with transformers .to() : do we want to cast rather than ignore ?
        # from typing import cast
        # self.model = cast(nn.Module, model).to(self.device)

    def get_loss(self, batch: HFTextBatch) -> BatchLoss:
        x = batch.get("input_ids").to(self.device)
        y = batch.get("labels")
        y = torch.Tensor(batch.get("labels"))
        y = y.to(self.device)
        attention_mask = batch.get("attention_mask").to(self.device)
        # forward pass
        output = self.model(input_ids=x, attention_mask=attention_mask)
        y_hat = output["logits"]
        # loss computation
        loss_fn = nn.CrossEntropyLoss()
        losses = [loss_fn(y_hat_sample, y_sample).detach().item() for y_hat_sample, y_sample in zip(y_hat, y)]
        return list(np.array(losses))


if __name__ == "__main__":

    ########################### USER USE-CASE #############################

    # IMDB Dataset
    imdb_dataset = load_dataset("imdb")
    imdb_dataset.set_format(columns=["text"])  # type: ignore

    sampled_imdb_dataset = DatasetDict(
        {
            "train": imdb_dataset["train"].shuffle(seed=42).select(range(10)),  # type: ignore
            "test": imdb_dataset["test"].shuffle(seed=42).select(range(2)),  # type: ignore
        }
    )

    # Preprocessing
    user_model, user_tokenizer = get_tokenizer_and_model(MODEL_NAME)

    def tokenize(x, tokenizer: PreTrainedTokenizer):
        result = tokenizer(x["text"], truncation=True, padding="max_length", max_length=128)
        return result

    # Data Collator automatically handles labels creation
    user_collate_fn = DataCollatorForLanguageModeling(tokenizer=user_tokenizer, mlm_probability=0.15)

    # Model training / fine-tuning
    user_tokenized_datasets = sampled_imdb_dataset.map(tokenize, fn_kwargs={"tokenizer": user_tokenizer}, batched=True)
    user_model = finetune_model(user_model, user_tokenizer, user_tokenized_datasets, user_collate_fn)

    ########################### USER DEFINED : Paname Adapters #############################

    # Instanciate Model Wrapper
    loss_estimator = MLMLossEstimator(user_model)

    # Add the membership information and build the MIADataset
    train_sampled_imdb_dataset = sampled_imdb_dataset["train"].map(lambda _: {"membership": 1})
    test_sampled_imdb_dataset = sampled_imdb_dataset["test"].map(lambda _: {"membership": 0})

    dataset = MIADataset(train_sampled_imdb_dataset)  # TODO only training sample for now

    # Build dataloader from dataset
    def get_dataloader_huggingface_text_dataset(
        dataset: MIADataset, tokenizer: PreTrainedTokenizer = user_tokenizer, batch_size: int = 4
    ) -> DataLoader:

        arrow_dataset = dataset.huggingface_dataset
        user_tokenized_datasets = arrow_dataset.map(tokenize, fn_kwargs={"tokenizer": user_tokenizer}, batched=True)
        torch_dataset = user_tokenized_datasets.select_columns(["input_ids", "attention_mask", "membership"])
        torch_dataset = torch_dataset.with_format(type="torch")
        # DataCollatorForLanguageModeling automatically handles labels creation
        data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm_probability=0.15)
        return DataLoader(torch_dataset, batch_size=batch_size, collate_fn=data_collator)  # type: ignore

    ########################### RUN get_loss #############################

    # Dataloader with Pytorch
    dataloader = get_dataloader_huggingface_text_dataset(dataset, user_tokenizer)

    # Loss computation only runs on LossEstimator
    def compute_loss(loss_estimator: LossEstimator, batch: HFTextBatch):
        return loss_estimator.get_loss(batch)

    # compute loss
    batch: HFTextBatch = next(iter(dataloader))
    batch_loss = loss_estimator.get_loss(batch)
    logger.info("Loss : %s", batch_loss)

    ###### Compute losses on neighbors of input data #######

    # Build sample neighbor on samples (pre-dataloader & preprocessing)
    def dummy_neighbor(x: dict[str, str]):
        """Non-batchable for now"""
        x["text"] = x["text"] + "aaa"
        return x

    neighbor_dataset_text = MIADataset(dataset.huggingface_dataset.map(dummy_neighbor, batched=False))
    dataloader_neighbors = get_dataloader_huggingface_text_dataset(neighbor_dataset_text, user_tokenizer)

    # Dataset from neighbor dataset
    batch: HFTextBatch = next(iter(dataloader_neighbors))
    batch_loss = loss_estimator.get_loss(batch)
    logger.info("Loss : %s", batch_loss)
