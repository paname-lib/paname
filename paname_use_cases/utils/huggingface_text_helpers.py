# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

from datasets import DatasetDict, load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizer,
    Trainer,
    TrainingArguments,
)


def load_imdb_dataset(seed: int, n_train: int, n_test: int) -> DatasetDict:
    """Load shuffled subsets of the ``stanfordnlp/imdb`` reviews dataset.

    Downloads the dataset from the Hugging Face Hub, keeps only the ``text``
    column, and returns ``n_train`` shuffled train reviews and ``n_test``
    shuffled test reviews.

    Parameters
    ----------

    seed : int
        Shuffle seed for the train split (the test split is shuffled with
        ``seed - 1``).
    n_train : int
        Number of train reviews to keep.
    n_test : int
        Number of test reviews to keep.

    Returns
    -------

    DatasetDict
        A dataset with ``train`` and ``test`` splits in ``text`` format.
    """
    imdb_dataset = load_dataset("stanfordnlp/imdb")
    imdb_dataset.set_format(columns=["text"])  # type: ignore
    return DatasetDict(
        {
            "train": imdb_dataset["train"].shuffle(seed=seed).select(range(n_train)),  # type: ignore
            "test": imdb_dataset["test"].shuffle(seed=seed - 1).select(range(n_test)),  # type: ignore
        }
    )


def load_causal_language_model_and_tokenizer(
    model_name: str, model_max_length=None, device_map="auto"
) -> tuple[PreTrainedModel, PreTrainedTokenizer]:
    model = AutoModelForCausalLM.from_pretrained(model_name, device_map=device_map)
    tokenizer = AutoTokenizer.from_pretrained(model_name, model_max_length=model_max_length)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        model.config.pad_token_id = model.config.eos_token_id  # type: ignore
    return model, tokenizer


def load_tokenizer(model_name: str, model_max_length=None, model=None) -> PreTrainedTokenizer:
    tokenizer = AutoTokenizer.from_pretrained(model_name, model_max_length=model_max_length)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        model.config.pad_token_id = model.config.eos_token_id  # type: ignore
    return tokenizer


def tokenize_text_batch(batch, tokenizer: PreTrainedTokenizer, max_length: int):
    return tokenizer(batch["text"], truncation=True, padding="max_length", max_length=max_length)


def finetune_language_model(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    dataset: DatasetDict,
    collate_fn,
    output_dir: str,
    num_train_epochs: int | float | None = None,
    seed: int = 42,
) -> PreTrainedModel:
    training_kwargs = {}
    if num_train_epochs is not None:
        training_kwargs["num_train_epochs"] = num_train_epochs

    training_args = TrainingArguments(output_dir, seed=seed, data_seed=seed, **training_kwargs)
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
