# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

"""BERT-base-cased + IMDB zoo entry — masked language model, fine-tuned.

This is a fine-tuning use-case : BERT is fine-tuned on a subset of the IMDB
training set using masked language modeling (MLM).

Members : IMDB training-set
Non-Members : IMDB testing-set
"""

from collections.abc import Callable

from datasets import Dataset as ArrowDataset
from datasets import DatasetDict, concatenate_datasets, load_dataset
from transformers import (
    AutoModelForMaskedLM,
    AutoTokenizer,
    BatchEncoding,
    DataCollatorForLanguageModeling,
    PreTrainedModel,
    PreTrainedTokenizer,
    Trainer,
    TrainingArguments,
    set_seed,
)

from paname.io.dataset import MIADataset
from paname.signal_extraction.estimators.huggingface_lm import (
    HuggingfaceLanguageModelingWrapper,
)
from paname.zoo.base import ZooEntry, ZooEntryCard
from paname.zoo.utils import build_huggingface_dataloader


MODEL_NAME = "bert-base-cased"
DATASET_NAME = "imdb"
N_MEMBERS = 24
N_NON_MEMBERS = 6
SEED = 42
MAX_LENGTH = 512


# --- Internal helpers ---


def _load_model_and_tokenizer() -> tuple[PreTrainedModel, PreTrainedTokenizer]:
    model = AutoModelForMaskedLM.from_pretrained(MODEL_NAME)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    return model, tokenizer


def _tokenize(examples: dict, tokenizer: PreTrainedTokenizer) -> BatchEncoding:
    return tokenizer(examples["text"], truncation=True, padding="max_length", max_length=MAX_LENGTH)


def _finetune_model(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    dataset: DatasetDict,
    collate_fn: Callable,
) -> PreTrainedModel:
    training_args = TrainingArguments("output/zoo-bert-imdb-mlm")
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


def _load_imdb_texts(split: str, n_samples: int) -> list[str]:
    """Load texts from an IMDB split."""
    ds = load_dataset(DATASET_NAME, split=split)
    ds = ds.shuffle(seed=SEED).select(range(min(n_samples, len(ds))))
    return ds["text"]


# --- Zoo entry callables ---


def _load_target_model() -> tuple[PreTrainedModel, PreTrainedTokenizer]:
    """Return (model, tokenizer) after fine-tuning BERT on IMDB train subset with MLM."""
    set_seed(SEED)
    model, tokenizer = _load_model_and_tokenizer()

    imdb_dataset = load_dataset(DATASET_NAME)
    imdb_dataset.set_format(columns=["text"])

    sampled_dataset = DatasetDict(
        {
            "train": imdb_dataset["train"].shuffle(seed=SEED).select(range(N_MEMBERS)),
            "test": imdb_dataset["test"].shuffle(seed=SEED).select(range(N_NON_MEMBERS)),
        }
    )

    tokenized_dataset = sampled_dataset.map(_tokenize, fn_kwargs={"tokenizer": tokenizer}, batched=True)
    collate_fn = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm_probability=0.15)
    model = _finetune_model(model, tokenizer, tokenized_dataset, collate_fn)

    return model, tokenizer


def _load_model_wrapper(model_and_tokenizer):
    model, tokenizer = model_and_tokenizer
    return HuggingfaceLanguageModelingWrapper(model, tokenizer, mlm=True)


def _load_target_model_dataset() -> MIADataset:
    """IMDB train = members (fine-tuned on), test = non-members."""
    member_texts = _load_imdb_texts("train", N_MEMBERS)
    non_member_texts = _load_imdb_texts("test", N_NON_MEMBERS)

    members = ArrowDataset.from_dict({"text": member_texts})
    members = members.map(lambda _: {"membership": 1})

    non_members = ArrowDataset.from_dict({"text": non_member_texts})
    non_members = non_members.map(lambda _: {"membership": 0})

    return MIADataset(concatenate_datasets([members, non_members]))


# --- Entry ---

bert_imdb_mlm = ZooEntry(
    card=ZooEntryCard(
        name="bert-base-cased-imdb-mlm",
        modality="text",
        task="masked_language_modeling",
        framework="huggingface",
        description=(
            "bert-base-cased fine-tuned on IMDB (MLM). " "IMDB train subset = members, test subset = non-members."
        ),
    ),
    load_target_model=_load_target_model,
    load_model_wrapper=_load_model_wrapper,
    load_target_model_dataset=_load_target_model_dataset,
    load_population_dataset=None,
    dataloader_builder=build_huggingface_dataloader,
    train_shadow_fn=None,
)
