# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

from collections.abc import Callable

from datasets import DatasetDict, concatenate_datasets, load_dataset
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    PreTrainedModel,
    PreTrainedTokenizer,
    Trainer,
    TrainingArguments,
    set_seed,
)

from paname.io.dataset import MIADataset
from paname.signal_extraction.model_wrappers.huggingface_lm import HuggingfaceLanguageModelingWrapper
from paname.use_cases.base import PanameUseCase


MODEL_NAME = "gpt2"
_SEED = 42
_N_TRAIN = 800
_N_TEST = 200
_MAX_LENGTH = 512
_BATCH_SIZE = 8


set_seed(_SEED)


def _load_model_and_tokenizer(model_name: str) -> tuple[PreTrainedModel, PreTrainedTokenizer]:
    model = AutoModelForCausalLM.from_pretrained(model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        model.config.pad_token_id = model.config.eos_token_id
    return model, tokenizer


def _finetune_model(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    dataset: DatasetDict,
    collate_fn: Callable,
) -> PreTrainedModel:
    training_args = TrainingArguments(
        "output/test-trainer-huggingface-clm-imdb",
        num_train_epochs=8,
    )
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


def _load_imdb_dataset() -> DatasetDict:
    imdb_dataset = load_dataset("imdb")
    imdb_dataset.set_format(columns=["text"])  # type: ignore
    return DatasetDict(
        {
            "train": imdb_dataset["train"].shuffle(seed=_SEED).select(range(_N_TRAIN)),  # type: ignore
            "test": imdb_dataset["test"].shuffle(seed=_SEED - 1).select(range(_N_TEST)),  # type: ignore
        }
    )


def _tokenize(batch, tokenizer: PreTrainedTokenizer):
    return tokenizer(batch["text"], truncation=True, padding="max_length", max_length=_MAX_LENGTH)


def _load_audit_dataset() -> MIADataset:
    imdb_dataset = _load_imdb_dataset()
    train_imdb_dataset = imdb_dataset["train"].map(lambda _: {"membership": 1})
    test_imdb_dataset = imdb_dataset["test"].map(lambda _: {"membership": 0})
    return MIADataset(concatenate_datasets([train_imdb_dataset, test_imdb_dataset]))


def huggingface_dataloader_builder(
    dataset: MIADataset,
    batch_size: int = _BATCH_SIZE,
) -> DataLoader:
    return DataLoader(
        dataset.huggingface_dataset,  # type: ignore
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
    )


def _load_model_wrapper() -> HuggingfaceLanguageModelingWrapper:
    imdb_dataset = _load_imdb_dataset()
    model, tokenizer = _load_model_and_tokenizer(MODEL_NAME)
    collate_fn = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
    tokenized_dataset = imdb_dataset.map(_tokenize, fn_kwargs={"tokenizer": tokenizer}, batched=True)
    finetuned_model = _finetune_model(model, tokenizer, tokenized_dataset, collate_fn)
    return HuggingfaceLanguageModelingWrapper(finetuned_model, tokenizer)


GPT2_IMDB = PanameUseCase(
    name="imdb_gpt2",
    model_wrapper_factory=_load_model_wrapper,
    audit_dataset_factory=_load_audit_dataset,
    dataloader_builder=huggingface_dataloader_builder,
    target_model_name=MODEL_NAME,
)
