# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

"""WikiText-2 CLM zoo entries — pretrained causal language models, no fine-tuning needed.

WikiText-2 is derived from Wikipedia. Its training split samples overlap with
the pretraining distribution of both GPT-2 (WebText) and Pythia (the Pile),
so they serve as likely members. The validation split serves as non-members.
"""

from datasets import Dataset as ArrowDataset
from datasets import concatenate_datasets, load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from paname.io.dataset import MIADataset
from paname.signal_extraction.estimators.huggingface_lm import HuggingfaceLanguageModelingWrapper
from paname.zoo.base import ZooEntry, ZooEntryCard
from paname.zoo.utils import build_huggingface_dataloader


DATASET_NAME = "Salesforce/wikitext"
DATASET_CONFIG = "wikitext-2-raw-v1"
N_MEMBERS = 200
N_NON_MEMBERS = 200
SEED = 42
MAX_LENGTH = 512


# Use-case internal helpers


def _load_model_and_tokenizer(model_name: str):
    model = AutoModelForCausalLM.from_pretrained(model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name, model_max_length=MAX_LENGTH)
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


def _load_target_model_dataset() -> MIADataset:
    """WikiText-2 train = members, validation = non-members."""
    member_texts = _load_wikitext_texts("train", N_MEMBERS)
    non_member_texts = _load_wikitext_texts("validation", N_NON_MEMBERS)

    members = ArrowDataset.from_dict({"text": member_texts})
    members = members.map(lambda _: {"membership": 1})

    non_members = ArrowDataset.from_dict({"text": non_member_texts})
    non_members = non_members.map(lambda _: {"membership": 0})

    return MIADataset(concatenate_datasets([members, non_members]))


# --- Factory ---


def _make_wikitext_clm_entry(model_name: str, card: ZooEntryCard) -> ZooEntry:
    def load_target_model():
        return _load_model_and_tokenizer(model_name)

    def load_model_wrapper(model_and_tokenizer):
        model, tokenizer = model_and_tokenizer
        return HuggingfaceLanguageModelingWrapper(model, tokenizer, mlm=False)

    return ZooEntry(
        card=card,
        load_target_model=load_target_model,
        load_model_wrapper=load_model_wrapper,
        load_target_model_dataset=_load_target_model_dataset,
        load_population_dataset=None,
        dataloader_builder=build_huggingface_dataloader,
        train_shadow_fn=None,
    )


# --- Entries ---

gpt2_wikitext = _make_wikitext_clm_entry(
    model_name="gpt2",
    card=ZooEntryCard(
        name="gpt2-wikitext",
        modality="text",
        task="causal_language_modeling",
        framework="huggingface",
        description=(
            "GPT-2 (pretrained on WebText) + WikiText-2. " "No fine-tuning: WikiText train samples are likely members."
        ),
    ),
)

pythia_wikitext = _make_wikitext_clm_entry(
    model_name="EleutherAI/pythia-70m",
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
)
