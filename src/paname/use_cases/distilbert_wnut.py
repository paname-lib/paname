# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

"""Use case: Pre-trained DistilBERT NER model on WNUT-17.

From https://huggingface.co/docs/transformers/tasks/token_classification
"""

import functools

from datasets import Dataset as ArrowDataset
from datasets import DatasetDict, concatenate_datasets, load_dataset
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizer,
    set_seed,
)

from paname.io.dataset import MIADataset
from paname.signal_extraction.model_wrappers.huggingface_token_classification import (
    HuggingfaceTokenClassificationWrapper,
)
from paname.use_cases.base import PanameUseCase


_MODEL_NAME = "stevhliu/my_awesome_wnut_model"
_SEED = 42
_N_TRAIN = 24
_N_TEST = 6
_BATCH_SIZE = 8


def _load_model_and_tokenizer(model_name: str) -> tuple[PreTrainedModel, PreTrainedTokenizer]:
    model = AutoModelForTokenClassification.from_pretrained(model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    return model, tokenizer


@functools.lru_cache(maxsize=1)
def _load_wnut_dataset() -> DatasetDict:
    set_seed(_SEED)
    wnut = load_dataset("wnut_17")
    wnut.set_format(columns=["tokens", "ner_tags"])  # type: ignore
    return DatasetDict(
        {
            "train": wnut["train"].shuffle(seed=_SEED).select(range(_N_TRAIN)),  # type: ignore
            "test": wnut["test"].shuffle(seed=_SEED - 1).select(range(_N_TEST)),  # type: ignore
        }
    )


def _build_membership_mia_dataset(member_dataset: ArrowDataset, non_member_dataset: ArrowDataset) -> MIADataset:
    members = member_dataset.map(lambda _: {"membership": 1})
    non_members = non_member_dataset.map(lambda _: {"membership": 0})
    return MIADataset(concatenate_datasets([members, non_members]))


def _load_audit_dataset() -> MIADataset:
    wnut_dataset = _load_wnut_dataset()
    return _build_membership_mia_dataset(wnut_dataset["train"], wnut_dataset["test"])


def _load_model_wrapper() -> HuggingfaceTokenClassificationWrapper:
    model, tokenizer = _load_model_and_tokenizer(_MODEL_NAME)
    return HuggingfaceTokenClassificationWrapper(model, tokenizer)


def _dataloader_builder(dataset: MIADataset, batch_size: int = _BATCH_SIZE) -> DataLoader:
    return DataLoader(
        dataset.huggingface_dataset,  # type: ignore
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
    )


DISTILBERT_WNUT = PanameUseCase(
    name="wnut_distilbert_ner",
    model_wrapper_factory=_load_model_wrapper,
    audit_dataset_factory=_load_audit_dataset,
    dataloader_builder=_dataloader_builder,
    target_model_name=_MODEL_NAME,
)
