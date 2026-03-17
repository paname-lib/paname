# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

"""GPT-2 + WikiText-2 zoo entry — causal language model, no fine-tuning needed.

GPT-2 was trained on WebText. WikiText-2 is derived from Wikipedia — its
training split samples overlap with GPT-2's training distribution, so they
serve as likely members. The validation split serves as non-members.

This mirrors the get_perplexity_huggingface_clm.py script scenario.
"""

from datasets import Dataset as ArrowDataset
from datasets import concatenate_datasets, load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from paname.io.dataset import MIADataset
from paname.signal_extraction.estimators.huggingface_lm import (
    HuggingfaceLanguageModelingWrapper,
)
from paname.zoo.base import ZooEntry, ZooEntryCard
from paname.zoo.utils import build_huggingface_dataloader


MODEL_NAME = "gpt2"
DATASET_NAME = "Salesforce/wikitext"
DATASET_CONFIG = "wikitext-2-raw-v1"
N_MEMBERS = 200
N_NON_MEMBERS = 200
SEED = 42
MAX_LENGTH = 512


# --- Internal helpers ---


def _load_model_and_tokenizer():
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, model_max_length=MAX_LENGTH)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        model.config.pad_token_id = model.config.eos_token_id
    return model, tokenizer


def _load_wikitext_texts(split: str, n_samples: int) -> list[str]:
    """Load non-empty texts from a WikiText-2 split."""
    ds = load_dataset(DATASET_NAME, DATASET_CONFIG, split=split)
    ds = ds.filter(lambda x: len(x["text"].strip()) > 50)
    ds = ds.shuffle(seed=SEED).select(range(min(n_samples, len(ds))))
    return ds["text"]


# --- Zoo entry callables ---


def _load_target_model():
    """Return (model, tokenizer) — no fine-tuning, GPT-2 already pretrained."""
    return _load_model_and_tokenizer()


def _load_model_wrapper(model_and_tokenizer):
    model, tokenizer = model_and_tokenizer
    return HuggingfaceLanguageModelingWrapper(model, tokenizer, mlm=False)


def _load_target_model_dataset() -> MIADataset:
    """WikiText-2 train = members, validation = non-members."""
    member_texts = _load_wikitext_texts("train", N_MEMBERS)
    non_member_texts = _load_wikitext_texts("validation", N_NON_MEMBERS)

    members = ArrowDataset.from_dict({"text": member_texts})
    members = members.map(lambda _: {"membership": 1})

    non_members = ArrowDataset.from_dict({"text": non_member_texts})
    non_members = non_members.map(lambda _: {"membership": 0})

    return MIADataset(concatenate_datasets([members, non_members]))


# --- Entry ---

gpt2_wikitext = ZooEntry(
    card=ZooEntryCard(
        name="gpt2-wikitext",
        modality="text",
        task="causal_language_modeling",
        framework="huggingface",
        description=(
            "GPT-2 (pretrained on WebText) + WikiText-2. " "No fine-tuning: WikiText train samples are likely members."
        ),
    ),
    _load_target_model=_load_target_model,
    _load_model_wrapper=_load_model_wrapper,
    _load_target_model_dataset=_load_target_model_dataset,
    _load_population_dataset=None,
    _dataloader_builder=build_huggingface_dataloader,
    _load_train_shadow=None,
)
