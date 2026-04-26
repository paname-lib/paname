# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

from collections.abc import Sequence

from datasets import Dataset as ArrowDataset
from datasets import DatasetDict, concatenate_datasets, load_dataset
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizer,
    Trainer,
    TrainingArguments,
)

from paname.io.collate import signal_aware_collate
from paname.io.dataset import MIADataset


def load_causal_language_model_and_tokenizer(
    model_name: str, model_max_length=None
) -> tuple[PreTrainedModel, PreTrainedTokenizer]:
    model = AutoModelForCausalLM.from_pretrained(model_name)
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


def load_imdb_dataset(seed: int, n_train: int, n_test: int) -> DatasetDict:
    imdb_dataset = load_dataset("imdb")
    imdb_dataset.set_format(columns=["text"])  # type: ignore
    return DatasetDict(
        {
            "train": imdb_dataset["train"].shuffle(seed=seed).select(range(n_train)),  # type: ignore
            "test": imdb_dataset["test"].shuffle(seed=seed - 1).select(range(n_test)),  # type: ignore
        }
    )


def build_membership_mia_dataset(member_dataset: ArrowDataset, non_member_dataset: ArrowDataset) -> MIADataset:
    members = member_dataset.map(lambda _: {"membership": 1})
    non_members = non_member_dataset.map(lambda _: {"membership": 0})
    return MIADataset(concatenate_datasets([members, non_members]))


def build_text_membership_mia_dataset(member_texts: Sequence[str], non_member_texts: Sequence[str]) -> MIADataset:
    member_dataset = ArrowDataset.from_dict({"text": member_texts})
    non_member_dataset = ArrowDataset.from_dict({"text": non_member_texts})
    return build_membership_mia_dataset(member_dataset, non_member_dataset)


def tokenize_text_batch(batch, tokenizer: PreTrainedTokenizer, max_length: int):
    return tokenizer(batch["text"], truncation=True, padding="max_length", max_length=max_length)


def huggingface_dataloader_builder(dataset: MIADataset, batch_size: int = 8) -> DataLoader:
    return DataLoader(
        dataset.huggingface_dataset,  # type: ignore
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        collate_fn=signal_aware_collate,
    )


def finetune_language_model(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    dataset: DatasetDict,
    collate_fn,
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
