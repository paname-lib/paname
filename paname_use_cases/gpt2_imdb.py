# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

import functools

from datasets import DatasetDict
from transformers import set_seed

from paname.config import _CACHE_PATH
from paname.io.dataset import PanameDataset
from paname.io.huggingface import make_dataloader_builder_huggingface, make_mia_dataset_huggingface
from paname.signal_extraction.model_wrappers.huggingface_lm import HuggingfaceCausalLMWrapper
from paname.use_case import PanameUseCase
from paname_use_cases.utils.huggingface_text_helpers import (
    load_causal_language_model_and_tokenizer,
    load_imdb_dataset,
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


def _load_audit_dataset() -> PanameDataset:
    imdb_dataset = _load_imdb_dataset()
    return make_mia_dataset_huggingface(imdb_dataset["train"], imdb_dataset["test"])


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
    dataloader_builder=make_dataloader_builder_huggingface(),
    target_model_name=_MODEL_NAME,
    seed=_SEED,
    reference_model_wrapper_factory=_load_reference_model_wrapper,
)
