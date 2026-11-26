# SPDX-FileCopyrightText: 2026 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

from typing import cast

import numpy as np
import pytest
from datasets import Dataset
from torch.utils.data import SequentialSampler

from paname.io.dataset import DataLoader
from paname.io.sklearn import make_dataloader_builder_sklearn, make_mia_dataset_sklearn, make_mia_inputs_sklearn


@pytest.fixture(name="train_test_split")
def train_test_split_fixture():
    X_train = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    y_train = np.array([0, 1, 0])
    X_test = np.array([[7.0, 8.0], [9.0, 10.0]])
    y_test = np.array([1, 1])
    return X_train, y_train, X_test, y_test


def test_make_mia_dataset_sklearn_assigns_membership_and_preserves_order(train_test_split):
    X_train, y_train, X_test, y_test = train_test_split

    dataset = make_mia_dataset_sklearn(X_train, y_train, X_test, y_test)

    assert len(dataset) == 5
    hf_dataset = cast(Dataset, dataset.ds)
    assert hf_dataset.column_names == ["x", "y", "membership"]
    assert hf_dataset["membership"] == [True, True, True, False, False]
    np.testing.assert_array_equal(np.asarray(hf_dataset["x"]), np.concatenate((X_train, X_test)))
    np.testing.assert_array_equal(np.asarray(hf_dataset["y"]), np.concatenate((y_train, y_test)))


def test_make_dataloader_builder_sklearn_defaults_to_full_numpy_batch(train_test_split):
    dataset = make_mia_dataset_sklearn(*train_test_split)

    dataloader = make_dataloader_builder_sklearn()(dataset)
    X_batch, y_batch = next(iter(dataloader))

    assert isinstance(dataloader, DataLoader)
    assert isinstance(dataloader.sampler, SequentialSampler)
    assert dataloader.drop_last is False
    assert len(dataloader) == 1
    assert isinstance(X_batch, np.ndarray)
    assert isinstance(y_batch, np.ndarray)
    np.testing.assert_array_equal(X_batch, np.concatenate((train_test_split[0], train_test_split[2])))
    np.testing.assert_array_equal(y_batch, np.concatenate((train_test_split[1], train_test_split[3])))


def test_make_dataloader_builder_sklearn_respects_batch_size_without_dropping_samples(train_test_split):
    dataset = make_mia_dataset_sklearn(*train_test_split)

    batches = list(make_dataloader_builder_sklearn(batch_size=2)(dataset))

    assert [len(X_batch) for X_batch, _ in batches] == [2, 2, 1]
    np.testing.assert_array_equal(np.concatenate([X_batch for X_batch, _ in batches]), np.asarray(dataset["x"]))


def test_make_mia_inputs_sklearn_returns_dataset_and_configured_builder(train_test_split):
    dataset, dataloader_builder = make_mia_inputs_sklearn(*train_test_split, batch_size=2)

    assert len(dataset) == 5
    assert len(list(dataloader_builder(dataset))) == 3


@pytest.mark.parametrize("batch_size", [0, -2])
def test_make_dataloader_builder_sklearn_rejects_invalid_batch_size(batch_size):
    with pytest.raises(ValueError, match="batch_size must be -1 or a positive integer"):
        make_dataloader_builder_sklearn(batch_size=batch_size)


def test_make_mia_dataset_sklearn_rejects_mismatched_split_lengths(train_test_split):
    X_train, y_train, X_test, y_test = train_test_split

    with pytest.raises(ValueError, match="Training features and labels have different lengths"):
        make_mia_dataset_sklearn(X_train, y_train[:-1], X_test, y_test)


def test_make_mia_dataset_sklearn_allows_omitting_test_split(train_test_split):
    X_train, y_train, _, _ = train_test_split
    dataset = make_mia_dataset_sklearn(X_train, y_train)

    assert len(dataset) == len(X_train)
    assert list(dataset.membership) == [True] * len(X_train)


def test_make_mia_dataset_sklearn_allows_omitting_train_split(train_test_split):
    _, _, X_test, y_test = train_test_split
    dataset = make_mia_dataset_sklearn(X_test=X_test, y_test=y_test)

    assert len(dataset) == len(X_test)
    assert list(dataset.membership) == [False] * len(X_test)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"X_train": np.ones((2, 1))},
        {"y_train": np.ones(2)},
        {"X_test": np.ones((2, 1))},
        {"y_test": np.ones(2)},
        {},
    ],
)
def test_make_mia_dataset_sklearn_rejects_incomplete_or_missing_splits(kwargs):
    with pytest.raises(ValueError):
        make_mia_dataset_sklearn(**kwargs)
