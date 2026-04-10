# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Use case: Pre-trained BERT NER model (dslim/bert-base-NER) on CoNLL-2003.

From https://huggingface.co/dslim/bert-base-NER
Dataset: https://huggingface.co/datasets/conll2003

The model was trained on the CoNLL-2003 train split, so train samples are
genuine *members* and test samples are *non-members*.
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


_MODEL_NAME = "dslim/bert-base-NER"
_SEED = 42
_N_TRAIN = 100
_N_TEST = 100
_BATCH_SIZE = 8


def _load_model_and_tokenizer(model_name: str) -> tuple[PreTrainedModel, PreTrainedTokenizer]:
    model = AutoModelForTokenClassification.from_pretrained(model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    return model, tokenizer


@functools.lru_cache(maxsize=1)
def _load_conll2003_dataset() -> DatasetDict:
    set_seed(_SEED)
    raw = load_dataset("lhoestq/conll2003")
    raw.set_format(columns=["tokens", "ner_tags"])  # type: ignore
    return DatasetDict(
        {
            "train": raw["train"].shuffle(seed=_SEED).select(range(_N_TRAIN)),  # type: ignore
            "test": raw["test"].shuffle(seed=_SEED - 1).select(range(_N_TEST)),  # type: ignore
        }
    )


def _build_membership_mia_dataset(member_dataset: ArrowDataset, non_member_dataset: ArrowDataset) -> MIADataset:
    members = member_dataset.map(lambda _: {"membership": 1})
    non_members = non_member_dataset.map(lambda _: {"membership": 0})
    return MIADataset(concatenate_datasets([members, non_members]))


def _load_audit_dataset() -> MIADataset:
    conll_dataset = _load_conll2003_dataset()
    return _build_membership_mia_dataset(conll_dataset["train"], conll_dataset["test"])


def _load_model_wrapper() -> HuggingfaceTokenClassificationWrapper:
    model, tokenizer = _load_model_and_tokenizer(_MODEL_NAME)
    return HuggingfaceTokenClassificationWrapper(model, tokenizer)


def _collate_fn(batch: list[dict]) -> dict:
    """Collate variable-length token sequences into lists (no stacking)."""
    return {key: [sample[key] for sample in batch] for key in batch[0]}


def _dataloader_builder(dataset: MIADataset, batch_size: int = _BATCH_SIZE) -> DataLoader:
    return DataLoader(
        dataset.huggingface_dataset,  # type: ignore
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        collate_fn=_collate_fn,
    )


BERT_CONLL2003 = PanameUseCase(
    name="conll2003_bert_ner",
    model_wrapper_factory=_load_model_wrapper,
    audit_dataset_factory=_load_audit_dataset,
    dataloader_builder=_dataloader_builder,
    target_model_name=_MODEL_NAME,
)
