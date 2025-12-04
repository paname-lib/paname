# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

import json
import logging
import logging.config
from typing import Any, TypedDict, Union

import numpy as np
import torch
import torch.nn as nn
from datasets import Dataset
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


class HuggingfaceCLMCustomDataBatchFormat(TypedDict):
    # TODO should it be used also in the train / train_shadow / finetune function to get the model ?
    input_ids: torch.Tensor
    labels: Union[np.ndarray, torch.Tensor]
    attention_mask: torch.Tensor


class HuggingfaceCLMCustom(LossEstimator):
    def __init__(self, model) -> None:
        self.model = model
        # TODO do we want to save it here ? Or we know it is already in the signature of get_loss method ?
        self.input_format = HuggingfaceCLMCustomDataBatchFormat

    def get_loss(self, batch: HuggingfaceCLMCustomDataBatchFormat) -> np.ndarray:
        """General interface : should be as agnostic as possible to be called by attack indifferently.

        #TODO What happend if we compute perplexity in this way ? https://huggingface.co/docs/transformers/perplexity
        Aren't we limited by the truncation of the tokenizer ?
        """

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

        return np.array(losses)


if __name__ == "__main__":

    ########################### USER USE-CASE #############################

    # Tokenizer (necessary for dataset preprocessing)
    user_model, user_tokenizer = get_tokenizer_and_model(MODEL_NAME)

    # Build Dataset transformed
    def tokenize_function(x, tokenizer):
        result = tokenizer(x["text"], truncation=True, padding="max_length", max_length=128)
        result["labels"] = result["input_ids"].copy()
        return result

    user_tokenize_function = lambda x: tokenize_function(x, user_tokenizer)

    # Text Dataset
    user_texts = [x * 40 for x in "abcdefghijklmnopqrstuvwxyz"]
    user_dataset_text_list_of_dict = [{"text": text} for i, text in enumerate(user_texts)]
    user_dataset_text = Dataset.from_list(user_dataset_text_list_of_dict)
    user_tokenized_datasets = user_dataset_text.map(user_tokenize_function, batched=True)

    # Data Collator
    user_collate_fn = DataCollatorWithPadding(tokenizer=user_tokenizer)

    # Model
    user_model = finetune_target_model(user_model, user_tokenizer, user_tokenized_datasets, user_collate_fn)

    ########################### USER DEFINED : Paname Adapters #############################

    # /!\ It assumes HuggingfaceCLMCustom.get_loss(batch) handles batches from the DATALOADER

    # Instanciate Model Wrapper
    custom_wrapped_model = HuggingfaceCLMCustom(user_model)

    ########################### RUN get_loss #############################

    # Use Case 1 : Dataloader with Pytorch
    torch_dataset = user_tokenized_datasets.select_columns(["input_ids", "attention_mask", "labels"])
    torch_dataset = torch_dataset.with_format(type="torch")
    data_collator = DataCollatorWithPadding(tokenizer=user_tokenizer)
    dataloader = torch.utils.data.DataLoader(torch_dataset, batch_size=4, collate_fn=data_collator)  # type: ignore

    # Loss computation only runs on LossEstimator
    def compute_loss(
        loss_estimator: LossEstimator, batch: Any
    ):  # TODO is batch typed here with e.g. and abstract class ?
        return loss_estimator.get_loss(batch)

    # compute loss
    first_batch: HuggingfaceCLMCustomDataBatchFormat = next(iter(dataloader))
    first_batch_loss = compute_loss(custom_wrapped_model, first_batch)
    logger.info(f"Losses : {first_batch_loss}")
