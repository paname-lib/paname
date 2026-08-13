# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""
To run a minimal Perplexity MIA :
uv run python scripts/run_mia.py run-mia --use-case-name MINISTRAL_FINEWEB_HF --mias Perplexity
"""

import functools
import logging
import random

from datasets import Dataset, load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Mistral3ForConditionalGeneration,
    PreTrainedModel,
    PreTrainedTokenizer,
    set_seed,
)
from transformers.models.auto.configuration_auto import CONFIG_MAPPING
from transformers.models.auto.modeling_auto import MODEL_FOR_CAUSAL_LM_MAPPING
from transformers.models.mistral3.configuration_mistral3 import Mistral3Config

from paname.io.dataset import MIADataset
from paname.io.huggingface import make_dataloader_builder_huggingface, make_mia_dataset_huggingface
from paname.signal_extraction.model_wrappers.huggingface_lm import HuggingfaceCausalLMWrapper
from paname.use_case import PanameUseCase


logger = logging.getLogger(f"paname.{__name__}")

CONFIG_MAPPING._extra_content["ministral3"] = Mistral3Config  # pylint: disable=protected-access
MODEL_FOR_CAUSAL_LM_MAPPING.register(Mistral3Config, Mistral3ForConditionalGeneration)  # type: ignore

# =====================
# CONFIG
# =====================

_MODEL_NAME = "mistralai/Ministral-3-3B-Base-2512"
_REFERENCE_MODEL = "gpt2"

_SEED = 42
_N_MEMBERS = 1000
_N_NON_MEMBERS = 1000
_MAX_LENGTH = 1_024
_REFERENCE_MAX_LENGTH = 1_024

# =====================
# UTILS
# =====================


def _stream_subsample(dataset, n_samples, max_scan=5000, seed: int = _SEED):
    buffer = []

    for i, example in enumerate(dataset):
        if i >= max_scan:
            break
        buffer.append(example)

    random.Random(seed).shuffle(buffer)
    return buffer[:n_samples]


# =====================
# DATA LOADING (STREAMING)
# =====================


@functools.lru_cache(maxsize=1)
def _load_fineweb_members() -> Dataset:
    set_seed(_SEED)

    ds = load_dataset(
        "HuggingFaceFW/fineweb",
        name="sample-10BT",  # On utilise le nom de la configuration officielle
        split="train",
        streaming=True,
    )

    samples = _stream_subsample(ds, _N_MEMBERS, seed=_SEED)

    return Dataset.from_dict({"text": [x["text"] for x in samples]})


@functools.lru_cache(maxsize=1)
def _load_fineweb_non_members() -> Dataset:
    set_seed(_SEED + 1)

    ds = load_dataset(
        "HuggingFaceFW/fineweb",
        name="CC-MAIN-2025-26",  # Indique le répertoire racine des données
        split="train",
        streaming=True,
    )

    samples = _stream_subsample(ds, _N_NON_MEMBERS, seed=_SEED + 1)

    return Dataset.from_dict({"text": [x["text"] for x in samples]})


# =====================
# MIA DATASET
# =====================


def _load_audit_dataset() -> MIADataset:
    members = _load_fineweb_members()
    non_members = _load_fineweb_non_members()

    return make_mia_dataset_huggingface(members, non_members)


# =====================
# MODEL
# =====================
def load_causal_language_model_and_tokenizer(
    model_name: str, model_max_length=None
) -> tuple[PreTrainedModel, PreTrainedTokenizer]:

    logger.info("Loading model %s", model_name)

    model = AutoModelForCausalLM.from_pretrained(model_name, dtype="auto", device_map="cuda")

    tokenizer = AutoTokenizer.from_pretrained(model_name, model_max_length=model_max_length)

    logger.debug("Loaded model class %s and tokenizer class %s", type(model).__name__, type(tokenizer).__name__)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        model.config.pad_token_id = model.config.eos_token_id

    return model, tokenizer


def _load_model_wrapper() -> HuggingfaceCausalLMWrapper:
    model, tokenizer = load_causal_language_model_and_tokenizer(
        _MODEL_NAME,
        model_max_length=_MAX_LENGTH,
    )
    return HuggingfaceCausalLMWrapper(model, tokenizer)


def _load_reference_model_wrapper() -> HuggingfaceCausalLMWrapper:
    model, tokenizer = load_causal_language_model_and_tokenizer(
        _REFERENCE_MODEL,
        model_max_length=_REFERENCE_MAX_LENGTH,
    )
    return HuggingfaceCausalLMWrapper(model, tokenizer)


# =====================
# USE CASE
# =====================

MINISTRAL_FINEWEB_HF = PanameUseCase(
    name="fineweb_ministral_3b_base",
    model_wrapper_factory=_load_model_wrapper,
    audit_dataset_factory=_load_audit_dataset,
    dataloader_builder=make_dataloader_builder_huggingface(),
    target_model_name=_MODEL_NAME,
    seed=_SEED,
    reference_model_wrapper_factory=_load_reference_model_wrapper,
)
