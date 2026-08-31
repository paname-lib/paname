# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

from datasets import DatasetDict, load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollator,
    PreTrainedModel,
    PreTrainedTokenizer,
    Trainer,
    TrainingArguments,
)


def load_causal_language_model_and_tokenizer(
    model_name: str, model_max_length: int | None = None
) -> tuple[PreTrainedModel, PreTrainedTokenizer]:
    model = AutoModelForCausalLM.from_pretrained(model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name, model_max_length=model_max_length)

    if tokenizer and tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        model.config.pad_token_id = model.config.eos_token_id  # type: ignore
    return model, tokenizer


def load_tokenizer(model_name: str, model_max_length: int | None = None, model=None) -> PreTrainedTokenizer:
    tokenizer = AutoTokenizer.from_pretrained(model_name, model_max_length=model_max_length)
    if tokenizer and tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        model.config.pad_token_id = model.config.eos_token_id  # type: ignore
    return tokenizer


def load_imdb_dataset(seed: int, n_train: int, n_test: int) -> DatasetDict:
    imdb_dataset = load_dataset("stanfordnlp/imdb")
    imdb_dataset.set_format(columns=["text"])  # type: ignore
    return DatasetDict(
        {
            "train": imdb_dataset["train"].shuffle(seed=seed).select(range(n_train)),  # type: ignore
            "test": imdb_dataset["test"].shuffle(seed=seed - 1).select(range(n_test)),  # type: ignore
        }
    )


def tokenize_text_batch(batch, tokenizer: PreTrainedTokenizer, max_length: int):
    return tokenizer(batch["text"], truncation=True, padding="max_length", max_length=max_length)


def finetune_language_model(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    dataset: DatasetDict,
    collate_fn: DataCollator,
    output_dir: str,
    num_train_epochs: int | float | None = None,
) -> PreTrainedModel:
    training_kwargs = {}
    if num_train_epochs is not None:
        training_kwargs["num_train_epochs"] = num_train_epochs

    training_args = TrainingArguments(output_dir, **training_kwargs)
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
