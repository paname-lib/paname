# SPDX-FileCopyrightText: 2026 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

from typing import cast

import pytest
from datasets import Dataset
from torch.utils.data import DataLoader, SequentialSampler

from paname.io.huggingface import (
    load_imdb_dataset,
    make_dataloader_builder_huggingface,
    make_mia_dataset_huggingface,
    make_mia_inputs_huggingface,
)


@pytest.fixture(name="train_test_split")
def train_test_split_fixture():
    train = Dataset.from_dict({"text": ["train one", "train two", "train three"]})
    test = Dataset.from_dict({"text": ["test one", "test two"]})
    return train, test


def test_make_mia_dataset_huggingface_assigns_membership_and_preserves_order(train_test_split):
    train, test = train_test_split

    dataset = make_mia_dataset_huggingface(train, test)

    assert len(dataset) == 5
    hf_dataset = cast(Dataset, dataset.ds)
    assert hf_dataset.column_names == ["text", "membership"]
    assert dataset["text"] == ["train one", "train two", "train three", "test one", "test two"]
    assert list(dataset.membership) == [True, True, True, False, False]


def test_make_dataloader_builder_huggingface_preserves_order_and_all_samples(train_test_split):
    dataset = make_mia_dataset_huggingface(*train_test_split)

    dataloader = cast(DataLoader, make_dataloader_builder_huggingface(batch_size=2)(dataset))
    batches = list(dataloader)

    assert isinstance(dataloader, DataLoader)
    assert isinstance(dataloader.sampler, SequentialSampler)
    assert dataloader.drop_last is False
    assert [len(batch["text"]) for batch in batches] == [2, 2, 1]
    assert [text for batch in batches for text in batch["text"]] == dataset["text"]


def test_make_dataloader_builder_huggingface_supports_custom_collation(train_test_split):
    dataset = make_mia_dataset_huggingface(*train_test_split)

    def collate_fn(batch):
        return [sample["text"].upper() for sample in batch]

    batches = list(make_dataloader_builder_huggingface(batch_size=3, collate_fn=collate_fn)(dataset))

    assert batches == [["TRAIN ONE", "TRAIN TWO", "TRAIN THREE"], ["TEST ONE", "TEST TWO"]]


def test_make_mia_inputs_huggingface_returns_dataset_and_configured_builder(train_test_split):
    dataset, dataloader_builder = make_mia_inputs_huggingface(*train_test_split, batch_size=2)

    assert len(dataset) == 5
    assert len(list(dataloader_builder(dataset))) == 3


@pytest.mark.parametrize("batch_size", [0, -1])
def test_make_dataloader_builder_huggingface_rejects_invalid_batch_size(batch_size):
    with pytest.raises(ValueError, match="batch_size must be a positive integer"):
        make_dataloader_builder_huggingface(batch_size=batch_size)


def test_make_mia_dataset_huggingface_allows_omitting_test_split(train_test_split):
    train, _ = train_test_split
    dataset = make_mia_dataset_huggingface(train)

    assert list(dataset.membership) == [True] * len(train)


def test_make_mia_dataset_huggingface_allows_omitting_train_split(train_test_split):
    _, test = train_test_split
    dataset = make_mia_dataset_huggingface(test_dataset=test)

    assert list(dataset.membership) == [False] * len(test)


def test_make_mia_dataset_huggingface_rejects_missing_or_empty_splits():
    with pytest.raises(ValueError, match="At least one train or test split"):
        make_mia_dataset_huggingface()
    with pytest.raises(ValueError, match="must contain at least one sample"):
        make_mia_dataset_huggingface(Dataset.from_dict({"text": []}))


def test_make_mia_dataset_huggingface_rejects_existing_membership_column():
    dataset = Dataset.from_dict({"text": ["sample"], "membership": [True]})

    with pytest.raises(ValueError, match="must not already contain a 'membership' column"):
        make_mia_dataset_huggingface(dataset)


@pytest.mark.huggingface
def test_load_imdb_dataset_returns_requested_splits():
    dataset = load_imdb_dataset(seed=42, n_train=10, n_test=5)

    assert set(dataset.keys()) == {"train", "test"}
    assert len(dataset["train"]) == 10
    assert len(dataset["test"]) == 5
    assert set(dataset["train"][0].keys()) == {"text"}
