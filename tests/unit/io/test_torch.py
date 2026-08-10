# SPDX-FileCopyrightText: 2026 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

import pytest
import torch
from torch.utils.data import DataLoader, SequentialSampler

from paname.io.torch import make_dataloader_torch, make_mia_dataset_torch, make_torch_mia_inputs


@pytest.fixture(name="train_test_split")
def train_test_split_fixture():
    X_train = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=torch.float32)
    y_train = torch.tensor([0, 1, 0], dtype=torch.int64)
    X_test = torch.tensor([[7.0, 8.0], [9.0, 10.0]], dtype=torch.float32)
    y_test = torch.tensor([1, 1], dtype=torch.int64)
    return X_train, y_train, X_test, y_test


def test_make_mia_dataset_torch_assigns_membership_and_preserves_order(train_test_split):
    X_train, y_train, X_test, y_test = train_test_split

    dataset = make_mia_dataset_torch(X_train, y_train, X_test, y_test)

    assert len(dataset) == 5
    assert dataset.huggingface_dataset.column_names == ["x", "y", "membership"]
    assert dataset.huggingface_dataset["membership"] == [True, True, True, False, False]
    torch.testing.assert_close(torch.tensor(dataset.huggingface_dataset["x"]), torch.cat((X_train, X_test)))
    torch.testing.assert_close(torch.tensor(dataset.huggingface_dataset["y"]), torch.cat((y_train, y_test)))


def test_make_dataloader_torch_defaults_to_full_tensor_batch(train_test_split):
    dataset = make_mia_dataset_torch(*train_test_split)

    dataloader = make_dataloader_torch()(dataset)
    X_batch, y_batch = next(iter(dataloader))

    assert isinstance(dataloader, DataLoader)
    assert isinstance(dataloader.sampler, SequentialSampler)
    assert dataloader.drop_last is False
    assert len(dataloader) == 1
    assert isinstance(X_batch, torch.Tensor)
    assert isinstance(y_batch, torch.Tensor)
    assert X_batch.dtype == torch.float32
    assert y_batch.dtype == torch.int64
    torch.testing.assert_close(X_batch, torch.cat((train_test_split[0], train_test_split[2])))
    torch.testing.assert_close(y_batch, torch.cat((train_test_split[1], train_test_split[3])))


def test_make_dataloader_torch_respects_batch_size_without_dropping_samples(train_test_split):
    dataset = make_mia_dataset_torch(*train_test_split)

    batches = list(make_dataloader_torch(batch_size=2)(dataset))

    assert [len(X_batch) for X_batch, _ in batches] == [2, 2, 1]
    torch.testing.assert_close(
        torch.cat([X_batch for X_batch, _ in batches]),
        torch.cat((train_test_split[0], train_test_split[2])),
    )


def test_make_torch_mia_inputs_returns_dataset_and_configured_builder(train_test_split):
    dataset, dataloader_builder = make_torch_mia_inputs(*train_test_split, batch_size=2)

    assert len(dataset) == 5
    assert len(list(dataloader_builder(dataset))) == 3


@pytest.mark.parametrize("batch_size", [0, -2])
def test_make_dataloader_torch_rejects_invalid_batch_size(batch_size):
    with pytest.raises(ValueError, match="batch_size must be -1 or a positive integer"):
        make_dataloader_torch(batch_size=batch_size)


def test_make_mia_dataset_torch_rejects_mismatched_split_lengths(train_test_split):
    X_train, y_train, X_test, y_test = train_test_split

    with pytest.raises(ValueError, match="Training features and labels have different lengths"):
        make_mia_dataset_torch(X_train, y_train[:-1], X_test, y_test)


def test_make_mia_dataset_torch_allows_omitting_test_split(train_test_split):
    X_train, y_train, _, _ = train_test_split
    dataset = make_mia_dataset_torch(X_train, y_train)

    assert len(dataset) == len(X_train)
    assert dataset["membership"] == [True] * len(X_train)


def test_make_mia_dataset_torch_allows_omitting_train_split(train_test_split):
    _, _, X_test, y_test = train_test_split
    dataset = make_mia_dataset_torch(X_test=X_test, y_test=y_test)

    assert len(dataset) == len(X_test)
    assert dataset["membership"] == [False] * len(X_test)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"X_train": torch.ones((2, 1))},
        {"y_train": torch.ones(2)},
        {"X_test": torch.ones((2, 1))},
        {"y_test": torch.ones(2)},
        {},
    ],
)
def test_make_mia_dataset_torch_rejects_incomplete_or_missing_splits(kwargs):
    with pytest.raises(ValueError):
        make_mia_dataset_torch(**kwargs)
