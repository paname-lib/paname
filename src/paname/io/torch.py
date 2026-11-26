# SPDX-FileCopyrightText: 2026 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Helpers for using map-style, iterable PyTorch datasets, and HuggingFace datasets in PANAME workflows."""

from collections.abc import Callable
from typing import Any

import numpy as np
from datasets import Dataset as HuggingFaceDataset
from torch.utils.data import ConcatDataset, Dataset, IterableDataset, default_collate

from paname.io.dataset import DataLoader, DataloaderBuilder, PanameDataset
from paname.utils.seeding import make_torch_generator


FULL_DATASET_BATCH_SIZE = -1


class _MIAConcatDataset(ConcatDataset):
    """Concatenated datasets with lazily materialized membership labels.

    The datasets are ordered member-first (train before test); the first
    ``member_count`` samples are members and the remainder non-members.
    """

    def __init__(self, datasets: list[Dataset], member_count: int) -> None:
        super().__init__(datasets)
        self._member_count = member_count

    @property
    def membership(self) -> np.ndarray:
        labels = np.zeros(len(self), dtype=np.bool_)
        labels[: self._member_count] = True
        return labels


class _MIAIterableDataset(IterableDataset):
    """Sequential iterable view over member and non-member datasets.

    The datasets are ordered member-first (train before test); the first
    ``member_count`` samples are members and the remainder non-members.
    """

    def __init__(self, datasets: list[Dataset], lengths: list[int], member_count: int) -> None:
        self.datasets = datasets
        self.lengths = lengths
        self._member_count = member_count

    def __iter__(self):
        for dataset, length in zip(self.datasets, self.lengths, strict=True):
            if isinstance(dataset, IterableDataset):
                yield from dataset
            else:
                for index in range(length):
                    yield dataset[index]

    def __getitem__(self, index: Any) -> Any:
        raise TypeError("Indexing is not supported by this iterable dataset backend.")

    def __len__(self) -> int:
        return sum(self.lengths)

    @property
    def membership(self) -> np.ndarray:
        labels = np.zeros(len(self), dtype=np.bool_)
        labels[: self._member_count] = True
        return labels


class HuggingFaceTorchDataset(Dataset):
    """Map-style PyTorch view of a HuggingFace dataset, yielding ``(x, y)``.

    Adapts a HuggingFace dataset to the supervised ``(x, y)`` convention
    expected by :func:`make_mia_dataset_torch` and :func:`make_dataloader_builder_torch`,
    without copying or converting the underlying storage: samples are read
    through the HuggingFace dataset on access.

    :func:`make_mia_dataset_torch` and :func:`make_mia_inputs_torch` build this
    adapter transparently when given a HuggingFace dataset and the
    ``input_column`` / ``target_column`` arguments, so it is only needed
    directly when the ``(x, y)`` view is reused outside of a MIA dataset.

    The column mapping is use-case specific, so it must be declared explicitly
    rather than guessed.

    Parameters
    ----------
    hf_dataset : datasets.Dataset
        Source HuggingFace dataset.
    input_column : str
        Column holding the model input (e.g. an image or a text).
    target_column : str
        Column holding the target (e.g. a label).

    Raises
    ------
    ValueError
        If ``input_column`` or ``target_column`` is not a column of
        ``hf_dataset``, or if both refer to the same column.
    """

    def __init__(self, hf_dataset: HuggingFaceDataset, input_column: str, target_column: str) -> None:
        if input_column == target_column:
            raise ValueError("input_column and target_column must refer to different columns.")
        missing = {input_column, target_column} - set(hf_dataset.column_names)
        if missing:
            raise ValueError(
                f"Columns {sorted(missing)} not found in HuggingFace dataset. "
                f"Available columns: {hf_dataset.column_names}."
            )
        self.hf_dataset = hf_dataset
        self.input_column = input_column
        self.target_column = target_column

    def __len__(self) -> int:
        return len(self.hf_dataset)

    def __getitem__(self, index: int) -> tuple[Any, Any]:
        item = self.hf_dataset[index]
        return item[self.input_column], item[self.target_column]


def _adapt_datasets(
    train_dataset: Dataset | HuggingFaceDataset | None,
    test_dataset: Dataset | HuggingFaceDataset | None,
    input_column: str | None,
    target_column: str | None,
) -> tuple[Dataset | None, Dataset | None]:
    """Adapt HuggingFace datasets to lazy :class:`HuggingFaceTorchDataset` views.

    ``input_column`` and ``target_column`` only apply to HuggingFace datasets:
    they are required when one of the source datasets is a HuggingFace dataset
    and rejected as a likely misuse otherwise. Mixed torch/HuggingFace
    train-test pairs are allowed, the column mapping only applying to the
    HuggingFace side.
    """
    if (
        (input_column is not None or target_column is not None)
        and not isinstance(train_dataset, HuggingFaceDataset)
        and not isinstance(test_dataset, HuggingFaceDataset)
    ):
        raise ValueError("input_column and target_column only apply to HuggingFace datasets.")
    if isinstance(train_dataset, HuggingFaceDataset):
        if input_column is None or target_column is None:
            raise ValueError(
                "train_dataset is a HuggingFace dataset: input_column and target_column must be provided "
                "to select the model input and target columns."
            )
        train_dataset = HuggingFaceTorchDataset(train_dataset, input_column=input_column, target_column=target_column)
    if isinstance(test_dataset, HuggingFaceDataset):
        if input_column is None or target_column is None:
            raise ValueError(
                "test_dataset is a HuggingFace dataset: input_column and target_column must be provided "
                "to select the model input and target columns."
            )
        test_dataset = HuggingFaceTorchDataset(test_dataset, input_column=input_column, target_column=target_column)
    return train_dataset, test_dataset


def _dataset_length(dataset: Dataset | None) -> int:
    if dataset is None:
        return 0
    try:
        return len(dataset)  # type: ignore[arg-type]
    except TypeError as error:
        raise TypeError("PyTorch datasets, including IterableDataset, must implement __len__.") from error


def _validate_datasets(
    train_dataset: Dataset | None,
    test_dataset: Dataset | None,
) -> tuple[int, int]:
    if train_dataset is None and test_dataset is None:
        raise ValueError("At least one train or test PyTorch dataset must be provided.")
    train_size = _dataset_length(train_dataset)
    test_size = _dataset_length(test_dataset)
    if train_size + test_size == 0:
        raise ValueError("The train/test PyTorch datasets must contain at least one sample.")
    return train_size, test_size


def make_mia_dataset_torch(
    train_dataset: Dataset | HuggingFaceDataset | None = None,
    test_dataset: Dataset | HuggingFaceDataset | None = None,
    input_column: str | None = None,
    target_column: str | None = None,
) -> PanameDataset:
    """Build a lazy :class:`PanameDataset` from PyTorch or HuggingFace train/test datasets.

    The source datasets are not traversed or copied. Samples are read through
    ``__getitem__`` or ``__iter__`` when the resulting dataset is iterated,
    and membership labels are materialized lazily when ``membership`` is read.

    HuggingFace datasets are adapted transparently to the supervised PyTorch
    ``(x, y)`` convention through a lazy :class:`HuggingFaceTorchDataset`
    view, so ``input_column`` and ``target_column`` must be provided whenever
    one of the source datasets is a HuggingFace dataset.

    PyTorch source datasets must follow the supervised PyTorch convention::

        x, y = dataset[index]

    In other words, each dataset must yield a tuple or list of exactly two
    elements. ``x`` contains the model inputs and may itself be structured, for
    example as a tensor, tuple, list, or dictionary of tensors. ``y`` contains
    the corresponding target. Iterable datasets must be finite, re-iterable,
    and implement ``__len__`` so membership labels remain aligned with scores.

    Parameters
    ----------
    train_dataset, test_dataset : torch.utils.data.Dataset or datasets.Dataset or None
        Member and non-member map-style or iterable datasets whose samples
        respect the ``(x, y)`` contract. HuggingFace datasets are accepted and
        adapted to the contract through ``input_column`` and ``target_column``.
        At least one non-empty dataset is required.
    input_column, target_column : str or None
        Columns of a HuggingFace source dataset holding the model input and
        the target. Required when a source dataset is a HuggingFace dataset,
        and must be left unset otherwise.

    Returns
    -------
    PanameDataset
        A lazy view exposing ``x``, ``y``, and ``membership`` for each sample.
    """
    train_dataset, test_dataset = _adapt_datasets(train_dataset, test_dataset, input_column, target_column)
    train_size, test_size = _validate_datasets(train_dataset, test_dataset)
    source_datasets = []
    if train_dataset is not None:
        source_datasets.append(train_dataset)
    if test_dataset is not None:
        source_datasets.append(test_dataset)

    lengths = [
        size for dataset, size in ((train_dataset, train_size), (test_dataset, test_size)) if dataset is not None
    ]
    if any(isinstance(dataset, IterableDataset) for dataset in source_datasets):
        dataset = _MIAIterableDataset(source_datasets, lengths, train_size)
    else:
        dataset = _MIAConcatDataset(source_datasets, train_size)
    return PanameDataset(dataset)


def make_dataloader_builder_torch(
    batch_size: int = 32,
    collate_fn: Callable[[list[Any]], Any] | None = None,
    transform: Callable[[Any], Any] | None = None,
    seed: int | None = None,
) -> DataloaderBuilder[Any]:
    """Create a deterministic dataloader builder for a PyTorch-backed PanameDataset.

    ``transform`` is applied lazily to each sample's ``x`` value before
    collation. Targets and membership metadata are left unchanged.
    ``collate_fn`` receives the original ``(x, y)`` samples after this optional
    transformation. Membership metadata remains on :class:`PanameDataset` and is
    not included in model inputs.

    ``seed`` controls a local PyTorch generator for the loader; iterator creation
    leaves the global RNG unchanged. Random transforms, datasets and custom
    collation must manage their own random generators.
    """
    if batch_size != FULL_DATASET_BATCH_SIZE and batch_size <= 0:
        raise ValueError("batch_size must be -1 or a positive integer.")

    def preprocess_and_collate(batch: list[Any]) -> Any:
        if transform is not None:
            batch = [(transform(x), y) for x, y in batch]
        return collate_fn(batch) if collate_fn is not None else default_collate(batch)

    def dataloader_builder(dataset: PanameDataset) -> DataLoader:
        if not isinstance(dataset.ds, Dataset):
            raise ValueError("make_dataloader_builder_torch requires a PyTorch-backed PanameDataset.")
        effective_batch_size = len(dataset) if batch_size == FULL_DATASET_BATCH_SIZE else batch_size
        return DataLoader(
            dataset.ds,
            batch_size=effective_batch_size,
            shuffle=False,
            generator=make_torch_generator(seed),
            drop_last=False,
            collate_fn=preprocess_and_collate,
        )

    return dataloader_builder


def make_mia_inputs_torch(
    train_dataset: Dataset | HuggingFaceDataset | None = None,
    test_dataset: Dataset | HuggingFaceDataset | None = None,
    batch_size: int = 32,
    collate_fn: Callable[[list[Any]], Any] | None = None,
    transform: Callable[[Any], Any] | None = None,
    input_column: str | None = None,
    target_column: str | None = None,
    seed: int | None = None,
) -> tuple[PanameDataset, DataloaderBuilder[Any]]:
    """Build the dataset and dataloader inputs for a PyTorch MIA workflow.

    Source datasets may be map-style or finite, sized, re-iterable PyTorch
    datasets yielding an ``(x, y)`` pair, or HuggingFace datasets adapted to
    that contract through ``input_column`` and ``target_column``. See
    :func:`make_mia_dataset_torch` for the complete sample contract.
    ``transform`` is applied lazily to each ``x`` by the dataloader builder.
    """
    dataset = make_mia_dataset_torch(
        train_dataset,
        test_dataset,
        input_column=input_column,
        target_column=target_column,
    )
    dataloader = make_dataloader_builder_torch(
        batch_size=batch_size, collate_fn=collate_fn, transform=transform, seed=seed
    )
    return dataset, dataloader
