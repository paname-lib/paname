"""
Dataset : Wikitext-2
Target Model : GPT2
Fine-tuning : NO
"""

# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

from datasets import Dataset, load_dataset

from paname.io.dataset import PanameDataset
from paname.io.huggingface import make_dataloader_builder_huggingface, make_mia_dataset_huggingface
from paname.signal_extraction.model_wrappers.huggingface_lm import HuggingfaceCausalLMWrapper
from paname.use_case import PanameUseCase
from paname_use_cases.utils.huggingface_text_helpers import (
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


def _load_wikitext_dataset(split: str, n_samples: int) -> Dataset:
    """Load non-empty texts from a WikiText-2 split."""
    ds = load_dataset(_DATASET_NAME, _DATASET_CONFIG, split=split)
    ds = ds.filter(lambda x: len(x["text"].strip()) > 50)
    ds = ds.shuffle(seed=_SEED).select(range(min(n_samples, len(ds))))
    return ds


def _load_audit_dataset() -> PanameDataset:
    """WikiText-2 train = members, validation = non-members."""
    members = _load_wikitext_dataset("train", _N_MEMBERS)
    non_members = _load_wikitext_dataset("validation", _N_NON_MEMBERS)
    return make_mia_dataset_huggingface(members, non_members)


## Model


def _load_model_wrapper() -> HuggingfaceCausalLMWrapper:
    model, tokenizer = load_causal_language_model_and_tokenizer(_MODEL_NAME, model_max_length=_MAX_LENGTH)
    return HuggingfaceCausalLMWrapper(model, tokenizer=tokenizer)


# Factory

GPT2_WIKITEXT = PanameUseCase(
    name=f"{_DATASET_NAME}_{_MODEL_NAME}",
    model_wrapper_factory=_load_model_wrapper,
    audit_dataset_factory=_load_audit_dataset,  # To split auto between calibration & audit
    dataloader_builder=make_dataloader_builder_huggingface(),
    target_model_name=_MODEL_NAME,
    seed=_SEED,
)
