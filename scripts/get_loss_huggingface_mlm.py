# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

# pylint: disable=redefined-outer-name

import json
import logging
import logging.config
from collections.abc import Callable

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
from paname.io.dataset import MIADataset
from paname.signal_extractor.huggingface_language_modeling_signal_extractor import (
    HuggingfaceBatch,
    HuggingfaceLanguageModelingSignalExtractor,
)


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

    # compute loss
    batch: HuggingfaceBatch = next(iter(dataloader))
    batch_loss = loss_estimator.get_loss(batch)
    logger.info("MLM Loss : %s", batch_loss)  # MLM Loss : [2.0969148 2.3826678 1.6364365 1.2348675]

    ###### Compute losses on neighbors of input data #######

    # Build sample neighbor on samples (pre-dataloader & preprocessing)
    def dummy_neighbor(x: dict[str, str]):
        """Non-batchable for now"""
        x["text"] = x["text"] + "aaa"
        return x

    neighbor_dataset_text = MIADataset(dataset.huggingface_dataset.map(dummy_neighbor, batched=False))
    dataloader_neighbors = get_dataloader_huggingface_text_dataset(neighbor_dataset_text, user_tokenizer)

    # Dataset from neighbor dataset
    batch: HuggingfaceBatch = next(iter(dataloader_neighbors))
    batch_loss = loss_estimator.get_loss(batch)
    logger.info("MLM Loss : %s", batch_loss)  # MLM Loss : [2.8764744 1.7552024 2.2622144 1.4773947]
