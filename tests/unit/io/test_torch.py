# SPDX-FileCopyrightText: 2026 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

import pytest
import torch
from datasets import Dataset as ArrowDataset
from torch.utils.data import Dataset, IterableDataset, SequentialSampler, TensorDataset

from paname.io.dataset import DataLoader, PanameDataset
from paname.io.torch import (
    HuggingFaceTorchDataset,
    make_dataloader_builder_torch,
    make_mia_dataset_torch,
    make_mia_inputs_torch,
)


@pytest.fixture(name="train_test_split")
def train_test_split_fixture():
    X_train = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=torch.float32)
    y_train = torch.tensor([0, 1, 0], dtype=torch.int64)
    X_test = torch.tensor([[7.0, 8.0], [9.0, 10.0]], dtype=torch.float32)
    y_test = torch.tensor([1, 1], dtype=torch.int64)
    return X_train, y_train, X_test, y_test


@pytest.fixture(name="torch_datasets")
def torch_datasets_fixture(train_test_split):
    X_train, y_train, X_test, y_test = train_test_split
    return TensorDataset(X_train, y_train), TensorDataset(X_test, y_test)


def test_make_mia_dataset_torch_assigns_membership_without_loading_samples(torch_datasets):
    train_dataset, test_dataset = torch_datasets

    dataset = make_mia_dataset_torch(train_dataset, test_dataset)

    assert len(dataset) == 5
    assert list(dataset.membership) == [True, True, True, False, False]


def test_make_mia_dataset_torch_rejects_slices(torch_datasets):
    dataset = make_mia_dataset_torch(*torch_datasets)

    with pytest.raises(TypeError):
        _ = dataset[:1]


def test_make_mia_dataset_torch_accepts_huggingface_datasets():
    train = ArrowDataset.from_dict({"img": ["a", "b"], "fine_label": [0, 1]})
    test = ArrowDataset.from_dict({"img": ["c"], "fine_label": [1]})

    dataset = make_mia_dataset_torch(train, test, input_column="img", target_column="fine_label")

    assert len(dataset) == 3
    assert list(dataset.membership) == [True, True, False]
    assert dataset[0] == ("a", 0)
    assert dataset[2] == ("c", 1)


def test_make_mia_dataset_torch_requires_columns_for_huggingface_datasets():
    train = ArrowDataset.from_dict({"img": ["a"], "fine_label": [0]})
    test = ArrowDataset.from_dict({"img": ["b"], "fine_label": [1]})

    with pytest.raises(ValueError, match="input_column and target_column"):
        make_mia_dataset_torch(train, test)
    with pytest.raises(ValueError, match="input_column and target_column"):
        make_mia_dataset_torch(train, input_column="img")


def test_make_mia_dataset_torch_rejects_columns_without_huggingface_datasets(torch_datasets):
    with pytest.raises(ValueError, match="only apply to HuggingFace datasets"):
        make_mia_dataset_torch(*torch_datasets, input_column="img", target_column="fine_label")


def test_make_mia_dataset_torch_accepts_mixed_huggingface_and_torch_datasets(train_test_split):
    _, _, X_test, y_test = train_test_split
    train = ArrowDataset.from_dict({"img": ["a", "b"], "fine_label": [0, 1]})

    dataset = make_mia_dataset_torch(
        train, TensorDataset(X_test, y_test), input_column="img", target_column="fine_label"
    )

    assert len(dataset) == 4
    assert list(dataset.membership) == [True, True, False, False]
    assert dataset[0] == ("a", 0)
    torch.testing.assert_close(dataset[2][0], X_test[0])
    assert dataset[2][1] == y_test[0].item()


def test_make_dataloader_builder_torch_defaults_to_batches_of_32(torch_datasets, train_test_split):
    train_dataset, test_dataset = torch_datasets
    mia_dataset = make_mia_dataset_torch(train_dataset, test_dataset)

    dataloader = make_dataloader_builder_torch()(mia_dataset)
    X_batch, y_batch = next(iter(dataloader))

    assert isinstance(dataloader, DataLoader)
    assert isinstance(dataloader.sampler, SequentialSampler)
    assert dataloader.drop_last is False
    assert len(dataloader) == 1
    torch.testing.assert_close(X_batch, torch.cat((train_test_split[0], train_test_split[2])))
    torch.testing.assert_close(y_batch, torch.cat((train_test_split[1], train_test_split[3])))


def test_make_dataloader_builder_torch_respects_batch_size_without_dropping_samples(torch_datasets):
    train_dataset, test_dataset = torch_datasets
    mia_dataset = make_mia_dataset_torch(train_dataset, test_dataset)

    batches = list(make_dataloader_builder_torch(batch_size=2)(mia_dataset))

    assert [len(X_batch) for X_batch, _ in batches] == [2, 2, 1]


@pytest.mark.parametrize("batch_size", [0, -2])
def test_make_dataloader_builder_torch_rejects_invalid_batch_size(batch_size):
    with pytest.raises(ValueError, match="batch_size must be -1 or a positive integer"):
        make_dataloader_builder_torch(batch_size=batch_size)


def test_make_dataloader_builder_torch_accepts_custom_collate_fn(torch_datasets, train_test_split):
    def collate(batch):
        return torch.stack([x for x, _ in batch]) + 1, torch.stack([y for _, y in batch])

    train_dataset, test_dataset = torch_datasets
    mia_dataset = make_mia_dataset_torch(train_dataset, test_dataset)
    builder = make_dataloader_builder_torch(batch_size=2, collate_fn=collate)
    X_batch, y_batch = next(iter(builder(mia_dataset)))

    torch.testing.assert_close(X_batch, train_test_split[0][:2] + 1)
    torch.testing.assert_close(y_batch, train_test_split[1][:2])


def test_make_dataloader_builder_torch_applies_transform_before_custom_collation(torch_datasets):
    train_dataset, test_dataset = torch_datasets
    mia_dataset = make_mia_dataset_torch(train_dataset, test_dataset)

    def collate(batch):
        return torch.stack([x for x, _ in batch])

    builder = make_dataloader_builder_torch(batch_size=2, collate_fn=collate, transform=lambda x: x + 1)
    X_batch = next(iter(builder(mia_dataset)))

    torch.testing.assert_close(X_batch, train_dataset.tensors[0][:2] + 1)


def test_make_mia_inputs_torch_preserves_lazy_loading_and_membership():
    class LazyDataset(Dataset):
        def __init__(self, offset, length):
            self.offset = offset
            self.length = length
            self.loads = 0

        def __len__(self):
            return self.length

        def __getitem__(self, index):
            self.loads += 1
            return torch.tensor([self.offset + index]), torch.tensor(index)

    train = LazyDataset(0, 3)
    test = LazyDataset(10, 2)

    mia_dataset = make_mia_dataset_torch(train, test)
    builder = make_dataloader_builder_torch(batch_size=2)

    assert train.loads == test.loads == 0
    assert list(mia_dataset.membership) == [True, True, True, False, False]
    first_X, _ = next(iter(builder(mia_dataset)))
    assert train.loads == 2
    assert test.loads == 0
    torch.testing.assert_close(first_X, torch.tensor([[0], [1]]))


def test_make_mia_inputs_torch_preserves_order(train_test_split):
    X_train, y_train, X_test, y_test = train_test_split
    mia_dataset, builder = make_mia_inputs_torch(
        TensorDataset(X_train, y_train),
        TensorDataset(X_test, y_test),
        batch_size=2,
    )

    batches = list(builder(mia_dataset))

    torch.testing.assert_close(torch.cat([X for X, _ in batches]), torch.cat((X_train, X_test)))
    torch.testing.assert_close(torch.cat([y for _, y in batches]), torch.cat((y_train, y_test)))


def test_make_mia_inputs_torch_configures_lazy_transform(torch_datasets):
    train_dataset, test_dataset = torch_datasets
    transform_calls = 0

    def transform(x):
        nonlocal transform_calls
        transform_calls += 1
        return x * 2

    mia_dataset, builder = make_mia_inputs_torch(
        train_dataset,
        test_dataset,
        batch_size=2,
        transform=transform,
    )

    assert transform_calls == 0
    X_batch, _ = next(iter(builder(mia_dataset)))
    assert transform_calls == 2
    torch.testing.assert_close(X_batch, train_dataset.tensors[0][:2] * 2)


def test_make_mia_inputs_torch_supports_structured_features():
    class StructuredDataset(Dataset):
        def __len__(self):
            return 2

        def __getitem__(self, index):
            return {"left": torch.tensor(index), "right": torch.tensor(index + 1)}, index

    mia_dataset, builder = make_mia_inputs_torch(StructuredDataset(), batch_size=2)

    X_batch, y_batch = next(iter(builder(mia_dataset)))

    torch.testing.assert_close(X_batch["left"], torch.tensor([0, 1]))
    torch.testing.assert_close(X_batch["right"], torch.tensor([1, 2]))
    torch.testing.assert_close(y_batch, torch.tensor([0, 1]))


def test_make_mia_inputs_torch_rejects_missing_or_empty_datasets():
    with pytest.raises(ValueError, match="At least one train or test"):
        make_mia_inputs_torch()
    with pytest.raises(ValueError, match="must contain at least one sample"):
        make_mia_inputs_torch(TensorDataset(torch.empty(0, 1), torch.empty(0, dtype=torch.long)))


def test_make_mia_inputs_torch_supports_sized_iterable_datasets():
    class Stream(IterableDataset):  # pylint: disable=abstract-method
        def __init__(self, values):
            self.values = values

        def __len__(self):
            return len(self.values)

        def __iter__(self):
            for value in self.values:
                yield torch.tensor([value]), torch.tensor(value)

    mia_dataset, builder = make_mia_inputs_torch(Stream([1, 2]), Stream([3]), batch_size=2)

    assert len(mia_dataset) == 3
    assert list(mia_dataset.membership) == [True, True, False]
    with pytest.raises(TypeError, match="Indexing is not supported"):
        _ = mia_dataset[0]

    first_pass = list(builder(mia_dataset))
    second_pass = list(builder(mia_dataset))
    for batches in (first_pass, second_pass):
        torch.testing.assert_close(torch.cat([X for X, _ in batches]), torch.tensor([[1], [2], [3]]))
        torch.testing.assert_close(torch.cat([y for _, y in batches]), torch.tensor([1, 2, 3]))


def test_make_mia_inputs_torch_rejects_unsized_iterable_datasets():
    class Stream(IterableDataset):  # pylint: disable=abstract-method
        def __iter__(self):
            yield torch.tensor([1]), torch.tensor(0)

    with pytest.raises(TypeError, match="must implement __len__"):
        make_mia_inputs_torch(Stream())


def test_torch_dataset_builder_rejects_unrelated_mia_dataset():
    source = TensorDataset(torch.tensor([[1]]), torch.tensor([0]))
    mia_dataset, builder = make_mia_inputs_torch(source)
    unrelated = PanameDataset(ArrowDataset.from_dict({"x": [[1]], "y": [0], "membership": [True]}))

    assert len(mia_dataset) == 1
    with pytest.raises(ValueError, match="requires a PyTorch-backed PanameDataset"):
        builder(unrelated)


def test_huggingface_torch_dataset_yields_input_and_target_columns():
    hf = ArrowDataset.from_dict({"img": ["a", "b", "c"], "fine_label": [0, 1, 0], "caption": ["x", "y", "z"]})

    torch_dataset = HuggingFaceTorchDataset(hf, input_column="img", target_column="fine_label")

    assert len(torch_dataset) == 3
    assert torch_dataset[1] == ("b", 1)


def test_huggingface_torch_dataset_rejects_unknown_columns():
    hf = ArrowDataset.from_dict({"img": ["a"], "fine_label": [0]})

    with pytest.raises(ValueError, match="not found in HuggingFace dataset"):
        HuggingFaceTorchDataset(hf, input_column="img", target_column="label")


def test_huggingface_torch_dataset_rejects_duplicate_columns():
    hf = ArrowDataset.from_dict({"img": ["a"], "fine_label": [0]})

    with pytest.raises(ValueError, match="must refer to different columns"):
        HuggingFaceTorchDataset(hf, input_column="fine_label", target_column="fine_label")


def test_huggingface_torch_dataset_feeds_torch_mia_inputs():
    train = ArrowDataset.from_dict({"img": ["a", "b"], "fine_label": [0, 1]})
    test = ArrowDataset.from_dict({"img": ["c"], "fine_label": [1]})

    mia_dataset, builder = make_mia_inputs_torch(
        HuggingFaceTorchDataset(train, input_column="img", target_column="fine_label"),
        HuggingFaceTorchDataset(test, input_column="img", target_column="fine_label"),
    )

    assert list(mia_dataset.membership) == [True, True, False]
    X_batch, y_batch = next(iter(builder(mia_dataset)))
    assert X_batch == ("a", "b", "c")
    torch.testing.assert_close(y_batch, torch.tensor([0, 1, 1]))


def test_make_mia_inputs_torch_accepts_huggingface_datasets():
    train = ArrowDataset.from_dict({"img": ["a", "b"], "fine_label": [0, 1]})
    test = ArrowDataset.from_dict({"img": ["c"], "fine_label": [1]})

    mia_dataset, builder = make_mia_inputs_torch(train, test, input_column="img", target_column="fine_label")

    assert list(mia_dataset.membership) == [True, True, False]
    X_batch, y_batch = next(iter(builder(mia_dataset)))
    assert X_batch == ("a", "b", "c")
    torch.testing.assert_close(y_batch, torch.tensor([0, 1, 1]))
