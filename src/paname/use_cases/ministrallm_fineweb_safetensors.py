# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

import random

from datasets import Dataset, load_dataset
from huggingface_hub import snapshot_download

from paname.io.dataset import MIADataset
from paname.signal_extraction.model_wrappers.safetensors_lm import VllmSignalExtractor
from paname.use_cases.base import PanameUseCase
from paname.use_cases.huggingface_text_helpers import (
    build_membership_mia_dataset,
    huggingface_dataloader_builder,
)


# =====================
# CONFIG
# =====================
_MODEL_NAME = "mistralai/Ministral-3-3B-Base-2512"
_REFERENCE_MODEL = "gpt2"

_SEED = 42
_N_MEMBERS = 1000
_N_NON_MEMBERS = 1000
_MAX_LENGTH = 32_000
_REFERENCE_MAX_LENGTH = 1_024

# =====================
# DATA LOADING
# =====================


def _stream_subsample(dataset, n_samples, max_scan=5000):
    buffer = []
    for i, example in enumerate(dataset):
        if i >= max_scan:
            break
        buffer.append(example)
    random.seed(_SEED)
    random.shuffle(buffer)
    return buffer[:n_samples]


def _load_fineweb_members() -> Dataset:
    ds = load_dataset("HuggingFaceFW/fineweb", name="sample-10BT", split="train", streaming=True)
    samples = _stream_subsample(ds, _N_MEMBERS)
    return Dataset.from_dict({"text": [x["text"] for x in samples]})


def _load_fineweb_non_members() -> Dataset:
    ds = load_dataset("HuggingFaceFW/fineweb", name="CC-MAIN-2025-26", split="train", streaming=True)
    samples = _stream_subsample(ds, _N_NON_MEMBERS)
    return Dataset.from_dict({"text": [x["text"] for x in samples]})


def _load_audit_dataset() -> MIADataset:
    members = _load_fineweb_members()
    non_members = _load_fineweb_non_members()
    return build_membership_mia_dataset(members, non_members)


# =====================
# vLLM MODEL WRAPPER
# =====================


def load_causal_language_model_and_tokenizer(
    model_name: str, model_max_length=None
) -> str:  # tuple[str, PreTrainedTokenizer]:
    """tokenizer = AutoTokenizer.from_pretrained(model_name, model_max_length=model_max_length)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        model.config.pad_token_id = model.config.eos_token_id"""

    safetensor_path = snapshot_download(repo_id="mistralai/Ministral-3-3B-Base-2512")

    return safetensor_path  # , tokenizer


def _load_model_wrapper() -> VllmSignalExtractor:
    model = load_causal_language_model_and_tokenizer(
        _MODEL_NAME,
        model_max_length=_MAX_LENGTH,
    )
    return VllmSignalExtractor(model, _MAX_LENGTH)


def _load_reference_model_wrapper() -> VllmSignalExtractor:
    model = load_causal_language_model_and_tokenizer(
        _REFERENCE_MODEL,
        model_max_length=_REFERENCE_MAX_LENGTH,
    )
    return VllmSignalExtractor(model, _REFERENCE_MAX_LENGTH)


# =====================
# USE CASE
# =====================

MINISTRAL_FINEWEB_SAFETENSORS = PanameUseCase(
    name="fineweb_ministral_3b_base_safetensors",
    model_wrapper_factory=_load_model_wrapper,
    audit_dataset_factory=_load_audit_dataset,
    dataloader_builder=huggingface_dataloader_builder,
    target_model_name=_MODEL_NAME,
    reference_model_wrapper_factory=_load_reference_model_wrapper,
)
