# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

import random

from datasets import Dataset, load_dataset
from huggingface_hub import hf_hub_download

from paname.io.dataset import MIADataset
from paname.signal_extraction.model_wrappers.gguf_lm import GGUFSignalExtractor
from paname.use_cases.base import PanameUseCase
from paname.use_cases.huggingface_text_helpers import (
    build_membership_mia_dataset,
    huggingface_dataloader_builder,
)


# =====================
# CONFIG
# =====================
_MODEL_NAME = "mistralai/Ministral-3-3B-Instruct-2512-GGUF"
_FILE_NAME = "Ministral-3-3B-Instruct-2512-Q8_0.gguf"
_REFERENCE_MODEL = "QuantFactory/gpt2-GGUF"
_REFERENCE_FILE_NAME = "gpt2.Q8_0.gguf"

_SEED = 42
_N_MEMBERS = 100
_N_NON_MEMBERS = 100
_MAX_LENGTH = 1_024
_N_BATCHS = 2_048
_N_THREADS = 1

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


def load_causal_language_model_and_tokenizer(model_name: str, file_name: str) -> str:

    # Downloading language model
    model_path = hf_hub_download(repo_id=model_name, filename=file_name, revision="main")
    return model_path


def _load_model_wrapper() -> GGUFSignalExtractor:
    model_path = load_causal_language_model_and_tokenizer(_MODEL_NAME, _FILE_NAME)

    return GGUFSignalExtractor(model_path=model_path, n_ctx=_MAX_LENGTH, n_batch=_N_BATCHS, n_threads=_N_THREADS)


def _load_reference_model_wrapper() -> GGUFSignalExtractor:
    model_path = load_causal_language_model_and_tokenizer(_REFERENCE_MODEL, _REFERENCE_FILE_NAME)

    return GGUFSignalExtractor(
        model_path=model_path, n_ctx=_REFERENCE_MAX_LENGTH, n_batch=_N_BATCHS, n_threads=_N_THREADS
    )


# =====================
# USE CASE
# =====================

MINISTRAL_FINEWEB_GGUF = PanameUseCase(
    name="fineweb_ministral_3b_base_gguf",
    model_wrapper_factory=_load_model_wrapper,
    audit_dataset_factory=_load_audit_dataset,
    dataloader_builder=huggingface_dataloader_builder,
    target_model_name=_MODEL_NAME,
    reference_model_wrapper_factory=_load_reference_model_wrapper,
)
