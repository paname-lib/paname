"""
Dataset : Wikitext-2
Target Model : GPT2
Fine-tuning : NO
"""

# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from paname.io.dataset import MIADataset
from paname.signal_extraction.model_wrappers.huggingface_lm import HuggingfaceLanguageModelingWrapper
from paname.use_cases.base import PanameUseCase
from paname.use_cases.huggingface_text_helpers import (
    build_text_membership_mia_dataset,
    huggingface_dataloader_builder,
    load_causal_language_model_and_tokenizer,
)


_SEED = 42

# Which Model
# model_name = "EleutherAI/pythia-70m"
_MODEL_NAME = "gpt2"

# Which Dataset
_DATASET_NAME = "Salesforce/wikitext"
_DATASET_CONFIG = "wikitext-2-raw-v1"

# Preprocessing parameters
_MAX_LENGTH = 512

# How many samples ?
_N_MEMBERS = 20
_N_NON_MEMBERS = 20


# Use-case internal helpers

## Data


def _load_wikitext_texts(split: str, n_samples: int) -> list[str]:
    """Load non-empty texts from a WikiText-2 split."""
    ds = load_dataset(_DATASET_NAME, _DATASET_CONFIG, split=split)
    ds = ds.filter(lambda x: len(x["text"].strip()) > 50)
    ds = ds.shuffle(seed=_SEED).select(range(min(n_samples, len(ds))))
    return ds["text"]


def _load_audit_dataset() -> MIADataset:
    """WikiText-2 train = members, validation = non-members."""
    member_texts = _load_wikitext_texts("train", _N_MEMBERS)
    non_member_texts = _load_wikitext_texts("validation", _N_NON_MEMBERS)
    return build_text_membership_mia_dataset(member_texts, non_member_texts)


## Model


def _load_model_wrapper() -> HuggingfaceLanguageModelingWrapper:
    model, tokenizer = load_causal_language_model_and_tokenizer(
        _MODEL_NAME, fix_pad_token=True, model_max_length=_MAX_LENGTH
    )
    return HuggingfaceLanguageModelingWrapper(model, tokenizer=tokenizer, mlm=False)


# Factory

GPT2_WIKITEXT = PanameUseCase(
    name=f"{_DATASET_NAME}_{_MODEL_NAME}",
    model_wrapper_factory=_load_model_wrapper,
    audit_dataset_factory=_load_audit_dataset,  # To split auto between calibration & audit
    dataloader_builder=huggingface_dataloader_builder,
    target_model_name=_MODEL_NAME,
)
