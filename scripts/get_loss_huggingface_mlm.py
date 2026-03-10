# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

# pylint: disable=redefined-outer-name

import json
import logging
import logging.config
from collections.abc import Callable

from datasets import DatasetDict, load_dataset
from transformers import (
    AutoModelForMaskedLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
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

MODEL_NAME = "bert-base-cased"
set_seed(42)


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


if __name__ == "__main__":

    ########################### USER USE-CASE #############################

    # IMDB Dataset
    imdb_dataset = load_dataset("imdb")
    imdb_dataset.set_format(columns=["text"])  # type: ignore

    sampled_imdb_dataset = DatasetDict(
        {
            "train": imdb_dataset["train"].shuffle().select(range(24)),  # type: ignore
            "test": imdb_dataset["test"].shuffle().select(range(6)),  # type: ignore
        }
    )

    # Preprocessing
    user_model, user_tokenizer = get_tokenizer_and_model(MODEL_NAME)

    def tokenize(x, tokenizer: PreTrainedTokenizer):
        result = tokenizer(x["text"], truncation=True, padding="max_length", max_length=512)
        return result

    # Data Collator automatically handles labels creation
    user_collate_fn = DataCollatorForLanguageModeling(tokenizer=user_tokenizer, mlm_probability=0.15)

    # Model training / fine-tuning
    user_tokenized_datasets = sampled_imdb_dataset.map(tokenize, fn_kwargs={"tokenizer": user_tokenizer}, batched=True)
    user_model = finetune_model(user_model, user_tokenizer, user_tokenized_datasets, user_collate_fn)

    ########################### USER DEFINED : Paname Adapters #############################

    # Instanciate Model Wrapper
    loss_estimator = HuggingfaceLanguageModelingSignalExtractor(user_model, user_tokenizer, mlm=True)

    # Add the membership information and build the MIADataset
    train_sampled_imdb_dataset = sampled_imdb_dataset["train"].map(lambda _: {"membership": 1})
    test_sampled_imdb_dataset = sampled_imdb_dataset["test"].map(lambda _: {"membership": 0})

    dataset = MIADataset(test_sampled_imdb_dataset)  # TODO only testing sample for now

    ########################### RUN get_loss #############################

    # compute loss
    batch_loss = loss_estimator.get_loss(dataset.huggingface_dataset)
    logger.info("MLM Loss : %s", batch_loss)  # TODO find why results are a little bit random
    # MLM Loss : [1.6818261 2.1912153 2.5329525 1.5968426 1.235304  4.446245 ]

    batch_loss_grad = loss_estimator.get_loss_gradient_wrt_last_layer(dataset.huggingface_dataset)
    logger.info("Loss gradients shape : %s", batch_loss_grad.shape)

    ###### Compute losses on neighbors of input data #######

    # Build sample neighbor on samples (pre-dataloader & preprocessing)
    def dummy_neighbor(x: dict[str, str]):
        """Non-batchable for now"""
        x["text"] = x["text"] + "aaa"
        return x

    neighbor_dataset_text = MIADataset(dataset.huggingface_dataset.map(dummy_neighbor, batched=False))

    # Dataset from neighbor dataset
    batch_loss = loss_estimator.get_loss(neighbor_dataset_text.huggingface_dataset)
    logger.info("MLM Loss : %s", batch_loss)  # TODO find why results are a little bit random
    # MLM Loss : [1.939566  2.50331   2.3889062 3.4681756 1.6228381 2.8935497]
