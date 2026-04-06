# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

import functools

from datasets import DatasetDict
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    PreTrainedModel,
    PreTrainedTokenizer,
    set_seed,
)

from paname.config import _CACHE_PATH
from paname.io.dataset import MIADataset
from paname.signal_extraction.model_wrappers.huggingface_lm import HuggingfaceLanguageModelingWrapper
from paname.use_cases.base import PanameUseCase
from paname.use_cases.huggingface_text_helpers import (
    build_membership_mia_dataset,
    finetune_language_model,
    huggingface_dataloader_builder,
    load_imdb_dataset,
    tokenize_text_batch,
)


_MODEL_NAME = "gpt2"
_SEED = 42
_N_TRAIN = 800
_N_TEST = 200
_MAX_LENGTH = 512
_BATCH_SIZE = 8
_OUTPUT_DIR = str(_CACHE_PATH / "test-trainer-huggingface-clm-imdb")


def _load_model_and_tokenizer(model_name: str) -> tuple[PreTrainedModel, PreTrainedTokenizer]:
    model = AutoModelForCausalLM.from_pretrained(model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        model.config.pad_token_id = model.config.eos_token_id
    return model, tokenizer


@functools.lru_cache(maxsize=1)
def _load_imdb_dataset() -> DatasetDict:
    set_seed(_SEED)
    return load_imdb_dataset(seed=_SEED, n_train=_N_TRAIN, n_test=_N_TEST)


def _load_audit_dataset() -> MIADataset:
    imdb_dataset = _load_imdb_dataset()
    return build_membership_mia_dataset(imdb_dataset["train"], imdb_dataset["test"])


def _load_model_wrapper() -> HuggingfaceLanguageModelingWrapper:
    imdb_dataset = _load_imdb_dataset()
    model, tokenizer = _load_model_and_tokenizer(_MODEL_NAME)
    collate_fn = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
    tokenized_dataset = imdb_dataset.map(
        tokenize_text_batch,
        fn_kwargs={"tokenizer": tokenizer, "max_length": _MAX_LENGTH},
        batched=True,
    )

    finetuned_model = finetune_language_model(
        model,
        tokenizer,
        tokenized_dataset,
        collate_fn,
        output_dir=_OUTPUT_DIR,
        num_train_epochs=8,
    )
    return HuggingfaceLanguageModelingWrapper(finetuned_model, tokenizer)


GPT2_IMDB = PanameUseCase(
    name="imdb_gpt2",
    model_wrapper_factory=_load_model_wrapper,
    audit_dataset_factory=_load_audit_dataset,
    dataloader_builder=lambda dataset, batch_size=_BATCH_SIZE: huggingface_dataloader_builder(
        dataset, batch_size=batch_size
    ),
    target_model_name=_MODEL_NAME,
)
