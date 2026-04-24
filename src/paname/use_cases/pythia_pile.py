# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""
Dataset : The Pile (monology/pile-uncopyrighted) for members,
          WikiText-103 validation for non-members
Target Model : Pythia-70m (EleutherAI/pythia-70m)
Fine-tuning : NO

Pythia-70m was trained on The Pile.  Members are drawn from The Pile
training data (via monology/pile-uncopyrighted, streaming mode).
Non-members come from WikiText-103 validation, which is not part of
The Pile.
"""

from datasets import load_dataset

from paname.io.dataset import MIADataset
from paname.signal_extraction.model_wrappers.huggingface_lm import HuggingfaceCausalLMWrapper
from paname.use_cases.base import PanameUseCase
from paname.use_cases.huggingface_text_helpers import (
    build_text_membership_mia_dataset,
    huggingface_dataloader_builder,
    load_causal_language_model_and_tokenizer,
)


_MODEL_NAME = "EleutherAI/pythia-70m"

_PILE_DATASET = "monology/pile-uncopyrighted"
_NON_MEMBER_DATASET = "Salesforce/wikitext"
_NON_MEMBER_CONFIG = "wikitext-103-raw-v1"

_MAX_LENGTH = 512
_SEED = 42

_N_MEMBERS = 20
_N_NON_MEMBERS = 20


def _load_pile_member_texts(n_samples: int) -> list[str]:
    """Load non-empty texts from The Pile training split (streaming)."""
    ds = load_dataset(_PILE_DATASET, split="train", streaming=True)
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
    member_texts = _load_pile_member_texts(_N_MEMBERS)
    non_member_texts = _load_wikitext_non_member_texts(_N_NON_MEMBERS)
    return build_text_membership_mia_dataset(member_texts, non_member_texts)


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
