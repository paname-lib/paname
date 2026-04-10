# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

import functools

from datasets import DatasetDict
from transformers import (
    AutoModelForMaskedLM,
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


_MODEL_NAME = "bert-base-cased"
_SEED = 42
_N_TRAIN = 24
_N_TEST = 6
_MAX_LENGTH = 512
_BATCH_SIZE = 8
_MLM_PROBABILITY = 0.15
_OUTPUT_DIR = str(_CACHE_PATH / "test-trainer-huggingface-mlm-imdb")


def _load_model_and_tokenizer(model_name: str) -> tuple[PreTrainedModel, PreTrainedTokenizer]:
    model = AutoModelForMaskedLM.from_pretrained(model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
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
    collate_fn = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm_probability=_MLM_PROBABILITY)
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
    )
    return HuggingfaceLanguageModelingWrapper(finetuned_model, tokenizer, mlm=True)


BERT_IMDB = PanameUseCase(
    name="imdb_bert_mlm",
    model_wrapper_factory=_load_model_wrapper,
    audit_dataset_factory=_load_audit_dataset,
    dataloader_builder=lambda dataset, batch_size=_BATCH_SIZE: huggingface_dataloader_builder(
        dataset, batch_size=batch_size
    ),
    target_model_name=_MODEL_NAME,
)
