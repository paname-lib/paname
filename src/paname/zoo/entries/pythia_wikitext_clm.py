# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

"""Pythia-70m + WikiText-2 zoo entry — causal language model, no fine-tuning needed.

Pythia (EleutherAI) was trained on the Pile, which includes English Wikipedia.
WikiText-2 is derived from Wikipedia, so its training split samples are likely
members of Pythia's training set. The validation split serves as non-members
(held-out, same distribution).

This makes Pythia ideal for MIA: ground-truth membership without fine-tuning.
"""

from datasets import Dataset as ArrowDataset
from datasets import concatenate_datasets, load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from paname.io.dataset import MIADataset
from paname.signal_extraction.estimators.huggingface_lm import HuggingfaceLanguageModelingWrapper
from paname.zoo.base import ZooEntry, ZooEntryCard
from paname.zoo.utils import build_huggingface_dataloader


MODEL_NAME = "EleutherAI/pythia-70m"
DATASET_NAME = "Salesforce/wikitext"
DATASET_CONFIG = "wikitext-2-raw-v1"
N_MEMBERS = 200
N_NON_MEMBERS = 200
SEED = 42
MAX_LENGTH = 512  # Pythia supports up to 2048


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
    # Filter out empty lines and section headers
    ds = ds.filter(lambda x: len(x["text"].strip()) > 50)
    ds = ds.shuffle(seed=SEED).select(range(min(n_samples, len(ds))))
    return ds["text"]


# --- Zoo entry callables ---


def _load_target_model():
    """Return (model, tokenizer) — no fine-tuning, Pythia already trained on the Pile."""
    return _load_model_and_tokenizer()


def _load_model_wrapper(model_and_tokenizer):
    model, tokenizer = model_and_tokenizer
    return HuggingfaceLanguageModelingWrapper(model, tokenizer, mlm=False)


def _load_target_model_dataset() -> MIADataset:
    """WikiText-2 train = members (in the Pile), validation = non-members."""
    member_texts = _load_wikitext_texts("train", N_MEMBERS)
    non_member_texts = _load_wikitext_texts("validation", N_NON_MEMBERS)

    members = ArrowDataset.from_dict({"text": member_texts})
    members = members.map(lambda _: {"membership": 1})

    non_members = ArrowDataset.from_dict({"text": non_member_texts})
    non_members = non_members.map(lambda _: {"membership": 0})

    return MIADataset(concatenate_datasets([members, non_members]))


# --- Entry ---

pythia_wikitext = ZooEntry(
    card=ZooEntryCard(
        name="pythia-70m-wikitext",
        modality="text",
        task="causal_language_modeling",
        framework="huggingface",
        description=(
            "EleutherAI/pythia-70m (pretrained on the Pile) + WikiText-2. "
            "No fine-tuning: Pile includes Wikipedia, so WikiText train samples are likely members."
        ),
    ),
    _load_target_model=_load_target_model,
    _load_model_wrapper=_load_model_wrapper,
    _load_target_model_dataset=_load_target_model_dataset,
    _load_population_dataset=None,
    _dataloader_builder=build_huggingface_dataloader,
    _load_train_shadow=None,
)
