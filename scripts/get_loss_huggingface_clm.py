# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

# pylint: disable=redefined-outer-name

import json
import logging
import logging.config
import random
from collections.abc import Callable

from datasets import Dataset, DatasetDict
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorWithPadding,
    PreTrainedModel,
    PreTrainedTokenizer,
    Trainer,
    TrainingArguments,
    set_seed,
)

from paname.config import env_config
from paname.io.dataset import MIADataset
from paname.signal_extractor.huggingface_language_modeling_signal_extractor import (
    HuggingfaceLanguageModelingSignalExtractor,
)


logging.config.dictConfig(json.loads(env_config.logging_conf_str))
logger = logging.getLogger(name="scripts")

MODEL_NAME = "gpt2"
set_seed(42)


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
    user_texts = ["".join(random.choices("abcdefghijklmnopqrstuvwxyz", k=40)) for _ in range(30)]
    arrow_dataset_list_of_dict = [{"text": text} for _, text in enumerate(user_texts)]
    full_dataset = Dataset.from_list(arrow_dataset_list_of_dict)

    # Split dataset
    full_dataset = full_dataset.train_test_split(test_size=0.2)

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
    # TODO : only testing split for now, as we don't handle DatasetDict in MIADataset
    dataset = MIADataset(test_dataset)

    ########################### RUN get_loss #############################

    # compute loss
    batch_loss = custom_wrapped_model.get_loss(dataset.huggingface_dataset)

    logger.info("CLM Loss : %s", batch_loss)
    # CLM Loss : [6.4908705 6.1169143 5.9797387 6.7290206 6.1448092 6.7175293]

    batch_loss_grad = custom_wrapped_model.get_loss_gradient_wrt_last_layer(dataset.huggingface_dataset)
    logger.info("Loss gradients shape : %s", batch_loss_grad.shape)

    ###### Compute losses on neighbors of input data #######

    # Build sample neighbor on samples (pre-dataloader & preprocessing)
    def dummy_neighbor(x: dict[str, str]):
        """Non-batchable for now"""
        x["text"] = x["text"] + "aaa"
        return x

    dataset_neighbor = MIADataset(dataset.huggingface_dataset.map(dummy_neighbor, batched=False))

    # Dataset from neighbor dataset
    batch_loss = custom_wrapped_model.get_loss(dataset_neighbor.huggingface_dataset)
    logger.info("CLM Loss : %s", batch_loss)
    # CLM Loss : [6.441917  6.3114395 6.1617446 6.902058  6.329633  6.901383 ]
