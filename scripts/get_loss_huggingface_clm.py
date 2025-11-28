# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

from typing import Tuple

import numpy as np
import torch.nn as nn
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, DataCollatorWithPadding
from transformers import DataCollatorWithPadding, Trainer, TrainingArguments

MODEL_NAME = "gpt2"


def get_tokenizer_and_model(MODEL_NAME):

    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)

    # Preprocessing
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        model.config.pad_token_id = model.config.eos_token_id
    return model, tokenizer


def finetune_target_model(model, tokenizer, tokenized_datasets, data_collator):  # TODO this is not a dataloader !!!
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
        eval_dataset=tokenized_datasets,
        data_collator=data_collator,
        processing_class=tokenizer,
    )
    trainer.train()

    return model


class HuggingfaceCLMCustom:
    def __init__(self, model) -> None:
        self.model = model

    def get_loss(self, batch: Tuple[np.ndarray]) -> np.ndarray:
        """General interface : should be as agnostic as possible to be called by attack indifferently.

        #TODO What happend if we compute perplexity in this way ? https://huggingface.co/docs/transformers/perplexity
        Aren't we limited by the truncation of the tokenizer ?

        TODO alternative is we handle text here, instead of expecting well crafted x,y. But that would imply :
            - tokenizer / preprossing is repatriated in the model wrapped
            - we loose get_loss overall consistency over all models as tuple of arrays
        """

        x = batch["input_ids"]
        y = batch["labels"]
        attention_mask = batch["attention_mask"]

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

    # Text Dataset
    texts = [x * 40 for x in "abcdefghijklmnopqrstuvwxyz"]

    # Tokenizer (necessary for dataset preprocessing)
    model, tokenizer = get_tokenizer_and_model(MODEL_NAME)

    # Build Dataset transformed
    def tokenize_function(x):
        result = tokenizer(x["text"], truncation=True, padding="max_length", max_length=128)
        result["labels"] = result["input_ids"].copy()
        return result

    dataset_text_list_of_dict = [{"text": text} for i, text in enumerate(texts)]
    dataset_text = Dataset.from_list(dataset_text_list_of_dict)
    tokenized_datasets = dataset_text.map(tokenize_function, batched=True)

    # Data Collator
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    # Model
    model = finetune_target_model(model, tokenizer, tokenized_datasets, data_collator)

    ########################### USER DEFINED : Paname Adapters #############################

    # /!\ It assumes HuggingfaceCLMCustom.get_loss(batch) handles batches from the DATALOADER

    # Instanciate Model Wrapper
    custom_wrapped_model = HuggingfaceCLMCustom(model)

    ########################### RUN get_loss #############################

    dataset_text_list_of_dict = [{"text": text} for i, text in enumerate(texts)]
    from datasets import Dataset

    dataset_text = Dataset.from_list(dataset_text_list_of_dict)

    def tokenize_function(x):
        result = tokenizer(x["text"], truncation=True, padding="max_length", max_length=128)
        result["labels"] = result["input_ids"].copy()
        return result

    tokenized_datasets = dataset_text.map(tokenize_function, batched=True)

    # Use Case 1 : Dataloader with Pytorch
    from transformers import DataCollatorWithPadding, Trainer, TrainingArguments

    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)
    import torch

    torch_dataset = tokenized_datasets.select_columns(["input_ids", "attention_mask", "labels"])
    torch_dataset = torch_dataset.with_format(type="torch")
    dataloader = torch.utils.data.DataLoader(torch_dataset, batch_size=4, collate_fn=data_collator)
    batch = next(iter(dataloader))

    # compute loss
    losses = custom_wrapped_model.get_loss(batch)
    print(f"Losses : {losses}")
