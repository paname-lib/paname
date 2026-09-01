"""
Dataset : PleIAs/WTO-Text
Target Model : PleIAs/Pleias-1.2b-Preview
Fine-tuning : YES (cf examples/others/mia_perplexity_Pleaias1.2B_finetuned_MIA.ipynb)

Tu run :

uv run python scripts/run_mia.py run-mia --use-case-name PLEIAS_WTOTEXT --mias Perplexity

#NOTE : avoid downloading all dataset ? (then can be used as functional test)
"""

# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

from datasets import Dataset, load_dataset
from paname_core.io.dataset import MIADataset
from paname_core.io.huggingface import make_dataloader_builder_huggingface, make_mia_dataset_huggingface
from paname_core.signal_extraction.model_wrappers.huggingface_lm import HuggingfaceCausalLMWrapper
from paname_core.use_case import PanameUseCase

from paname.use_cases.huggingface_text_helpers import (
    load_causal_language_model_and_tokenizer,
)


_SEED = 42


_MODEL_NAME = "peren-gouv/Pleias1.2B-FT-PleiasWTOText"
_DATASET_NAME = "PleIAs/WTO-Text"

# Preprocessing parameters
_MAX_LENGTH = 512

# How many samples ?
_N_MEMBERS = 250
_N_NON_MEMBERS = 250

_MEMBERS_ID_START = 0
_N_NON_MEMBERS_ID_START = 4000


# Use-case internal helpers

## Data


def load_pleiaswtotext_dataset(dataset: Dataset, start: int, stop: int) -> Dataset:
    """
    Load non-empty texts from a Pleias common corpus split.
    """
    dataset = dataset.filter(lambda x: len(x["text"].strip()) > 50)
    dataset = dataset.select(range(start, min(stop, len(dataset))))
    return dataset


def _load_audit_dataset() -> MIADataset:
    """
    PleIAs/WTO-Text.

    Ids 0 to 1999 : members
    Ids 2000 to 2499 : non members

    Seed set to 42 (same as finetuning settings to reproduce members and non members)
    """
    dataset = load_dataset("PleIAs/WTO-Text", split="train")
    dataset = dataset.shuffle(seed=_SEED)
    members = load_pleiaswtotext_dataset(dataset, _MEMBERS_ID_START, _MEMBERS_ID_START + _N_MEMBERS)
    non_members = load_pleiaswtotext_dataset(dataset, _N_NON_MEMBERS_ID_START, _N_NON_MEMBERS_ID_START + _N_NON_MEMBERS)
    return make_mia_dataset_huggingface(members, non_members)


## Model
def _load_model_wrapper() -> HuggingfaceCausalLMWrapper:
    model, tokenizer = load_causal_language_model_and_tokenizer(_MODEL_NAME, model_max_length=_MAX_LENGTH)
    tokenizer.pad_token = tokenizer.convert_ids_to_tokens(3)
    return HuggingfaceCausalLMWrapper(model, tokenizer=tokenizer)


# Factory

PLEIAS_WTOTEXT = PanameUseCase(
    name=f"{_DATASET_NAME}_{_MODEL_NAME}",
    model_wrapper_factory=_load_model_wrapper,
    audit_dataset_factory=_load_audit_dataset,  # To split auto between calibration & audit
    dataloader_builder=make_dataloader_builder_huggingface(),
    target_model_name=_MODEL_NAME,
)
