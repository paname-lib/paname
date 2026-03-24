"""
Dataset : Wikitext-2
Target Model : Pythia 70m
Fine-tuning : NO
"""

# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT


from datasets import Dataset as ArrowDataset
from datasets import concatenate_datasets, load_dataset
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer

from paname.io.dataset import MIADataset
from paname.signal_extraction.model_wrappers.huggingface_lm import HuggingfaceLanguageModelingWrapper
from paname.use_cases.base import PanameUseCase


SEED = 42

# Which Model
model_name = "EleutherAI/pythia-70m"

# Which Dataset
DATASET_NAME = "Salesforce/wikitext"
DATASET_CONFIG = "wikitext-2-raw-v1"

# Preprocessing parameters
MAX_LENGTH = 512

# How many samples ?
N_MEMBERS = 20
N_NON_MEMBERS = 20


# Use-case internal helpers

## Data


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


def huggingface_dataloader_builder(
    dataset: MIADataset,
    batch_size: int = 8,
    shuffle: bool = False,
    drop_last: bool = False,
) -> DataLoader:
    """DataLoader for HuggingFace language models.

    Tokenization is handled a-priori by the Huggingface Model Wrapper.

    Parameters
    ----------
    dataset : MIADataset
        The dataset to load.
    batch_size : int, default=32
        Number of samples per batch.
    shuffle : bool, default=False
        Whether to shuffle the dataset.
    drop_last : bool, default=False
        Whether to drop the last incomplete batch.

    Returns
    -------
    DataLoader
        A PyTorch DataLoader yielding huggingface BatchEncodings dicts.
    """

    return DataLoader(
        dataset.huggingface_dataset,  # type: ignore
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
    )


## Model


def _load_model_and_tokenizer(model_name: str):
    model = AutoModelForCausalLM.from_pretrained(model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name, model_max_length=MAX_LENGTH)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        model.config.pad_token_id = model.config.eos_token_id
    return model, tokenizer


def load_target_model():
    return _load_model_and_tokenizer(model_name)[0]


def load_model_wrapper_kwargs():
    return {"tokenizer": _load_model_and_tokenizer(model_name)[1], "mlm": False}


# Factory

PYTHIA70M_WIKITEXT = PanameUseCase(
    target_model_factory=load_target_model,
    model_wrapper_kwargs_factory=load_model_wrapper_kwargs,
    # TODO not consistent with ModelWrapper Mixins. Handle in another MR.
    model_wrapper=HuggingfaceLanguageModelingWrapper,  # type: ignore
    target_model_dataset_factory=_load_target_model_dataset,  # To split auto between calibration & audit
    dataloader_builder=huggingface_dataloader_builder,  # TODO Maybe should be in dataset ?
)
