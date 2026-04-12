# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

import functools

from datasets import DatasetDict
from transformers import (
    DataCollatorForLanguageModeling,
    set_seed,
)

from paname.config import _CACHE_PATH
from paname.io.dataset import MIADataset
from paname.signal_extraction.model_wrappers.huggingface_lm import HuggingfaceCausalLMWrapper
from paname.use_cases.base import PanameUseCase
from paname.use_cases.huggingface_text_helpers import (
    build_membership_mia_dataset,
    finetune_language_model,
    huggingface_dataloader_builder,
    load_causal_language_model_and_tokenizer,
    load_imdb_dataset,
    tokenize_text_batch,
)


_MODEL_NAME = "gpt2"
_SEED = 42
_N_TRAIN = 800
_N_TEST = 200
_MAX_LENGTH = 512
_OUTPUT_DIR = str(_CACHE_PATH / "test-trainer-huggingface-clm-imdb")


@functools.lru_cache(maxsize=1)
def _load_imdb_dataset() -> DatasetDict:
    set_seed(_SEED)
    return load_imdb_dataset(seed=_SEED, n_train=_N_TRAIN, n_test=_N_TEST)


def _load_audit_dataset() -> MIADataset:
    imdb_dataset = _load_imdb_dataset()
    return build_membership_mia_dataset(imdb_dataset["train"], imdb_dataset["test"])


def _load_model_wrapper() -> HuggingfaceCausalLMWrapper:
    model, tokenizer = load_causal_language_model_and_tokenizer(_MODEL_NAME, model_max_length=_MAX_LENGTH)
    return HuggingfaceCausalLMWrapper(model, tokenizer)

def _load_reference_model_wrapper() -> HuggingfaceCausalLMWrapper:
    model, tokenizer = load_causal_language_model_and_tokenizer("erwanf/gpt2-mini", model_max_length=_MAX_LENGTH)
    return HuggingfaceCausalLMWrapper(model, tokenizer)


GPT2_IMDB = PanameUseCase(
    name="imdb_gpt2",
    model_wrapper_factory=_load_model_wrapper,
    audit_dataset_factory=_load_audit_dataset,
    dataloader_builder=huggingface_dataloader_builder,
    target_model_name=_MODEL_NAME,
    reference_model_wrapper_factory=_load_reference_model_wrapper
)
