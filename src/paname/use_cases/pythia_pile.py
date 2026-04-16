# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""
Dataset : iamgroot42/mimir
Target Model : Pythia-70m (EleutherAI/pythia-70m)
Fine-tuning : NO

Pythia-70m was trained on The Pile.
Leveraging work from MIMIR to split members / non-members.

Reference : 
- https://github.com/imperial-aisp/mia_llms_benchmark
- https://huggingface.co/datasets/iamgroot42/mimir
- https://github.com/iamgroot42/mimir
- https://github.com/iamgroot42/mimir/blob/main/data/create_datasets.py
"""

from typing import Literal

from datasets import load_dataset

from paname.io.dataset import MIADataset
from paname.signal_extraction.model_wrappers.huggingface_lm import HuggingfaceCausalLMWrapper
from paname.use_cases.base import PanameUseCase
from paname.use_cases.huggingface_text_helpers import (
    build_text_membership_mia_dataset,
    huggingface_dataloader_builder,
    load_causal_language_model_and_tokenizer,
)

Split = Literal["train", "test"]

_MODEL_NAME = "EleutherAI/pythia-70m"

_PILE_DATASET = "monology/pile-uncopyrighted"
_NON_MEMBER_DATASET = "Salesforce/wikitext"
_NON_MEMBER_CONFIG = "wikitext-103-raw-v1"

_MAX_LENGTH = 512
_SEED = 42

_N_MEMBERS = 200
_N_NON_MEMBERS = 200


def _load_pile_split_texts(n_samples: int, split: Split="train") -> list[str]:
    """Load non-empty texts from The Pile training or testing split (streaming).
    Note that it is important to have same distribution between members and non members so that 
    membership signal only derives from model behaviour. """
    mimir = load_dataset("iamgroot42/mimir", "pile", split="13_0.8")
    members = mimir["member"]
    non_members = mimir["nonmember"]
    
    ds = load_dataset(_PILE_DATASET, split=split, streaming=True)
    texts: list[str] = []
    for row in ds:
        text = row["text"].strip()
        if len(text) > 50:
            texts.append(text)
        if len(texts) >= n_samples:
            break
    return texts


def _load_wikitext_non_member_texts(n_samples: int) -> list[str]:
    """Load non-empty texts from WikiText-103 validation split."""
    ds = load_dataset(_NON_MEMBER_DATASET, _NON_MEMBER_CONFIG, split="validation")
    ds = ds.filter(lambda x: len(x["text"].strip()) > 50)
    ds = ds.shuffle(seed=_SEED).select(range(min(n_samples, len(ds))))
    return ds["text"]


def _load_audit_dataset() -> MIADataset:
    """Pile train = members, WikiText-103 validation = non-members."""
    # member_texts = _load_pile_split_texts(_N_MEMBERS, split="train")
    # non_member_texts = _load_pile_split_texts(_N_NON_MEMBERS, split="test")
    # _load_wikitext_non_member_texts(_N_NON_MEMBERS)
    mimir = load_dataset("iamgroot42/mimir", "pile", split="13_0.8")
    members = mimir["member"]
    non_members = mimir["nonmember"]
    return build_text_membership_mia_dataset(members, non_members)


def _load_model_wrapper() -> HuggingfaceCausalLMWrapper:
    model, tokenizer = load_causal_language_model_and_tokenizer(_MODEL_NAME, model_max_length=_MAX_LENGTH)
    return HuggingfaceCausalLMWrapper(model, tokenizer=tokenizer)


PYTHIA_PILE = PanameUseCase(
    name=f"pile_{_MODEL_NAME}",
    model_wrapper_factory=_load_model_wrapper,
    audit_dataset_factory=_load_audit_dataset,
    dataloader_builder=huggingface_dataloader_builder,
    target_model_name=_MODEL_NAME,
)
