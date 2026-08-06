# SPDX-FileCopyrightText: 2026 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Helpers for building PANAME inputs from PyTorch tensors."""

from collections.abc import Callable

import torch
from datasets import Dataset as ArrowDataset
from torch.utils.data import DataLoader

from paname.io.dataset import MIADataset
from paname.typing import TorchBatch


FULL_DATASET_BATCH_SIZE = -1
TorchDataloaderBuilder = Callable[[MIADataset], DataLoader[TorchBatch]]


def _validate_split(X: torch.Tensor, y: torch.Tensor, split_name: str) -> None:
    if X.ndim == 0 or y.ndim == 0:
        raise ValueError(f"{split_name} features and labels must have a sample dimension.")
    if len(X) != len(y):
        raise ValueError(f"{split_name} features and labels have different lengths: {len(X)} and {len(y)}.")


def make_mia_dataset_torch(
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    X_test: torch.Tensor,
    y_test: torch.Tensor,
) -> MIADataset:
    """Build an :class:`MIADataset` from a PyTorch train/test split.

    Training samples are marked as members and test samples as non-members.
    Their original order is preserved, with all training samples first. Input
    tensors are detached and moved to CPU before being stored in the underlying
    Arrow dataset.

    Parameters
    ----------
    X_train, y_train : torch.Tensor
        Features and labels used to train the target model.
    X_test, y_test : torch.Tensor
        Features and labels not used to train the target model.

    Returns
    -------
    MIADataset
        A dataset with ``x``, ``y``, and boolean ``membership`` columns.

    Raises
    ------
    ValueError
        If features and labels from a split have different lengths, have no
        sample dimension, have incompatible shapes, or if the combined dataset
        is empty.
    """

    _validate_split(X_train, y_train, "Training")
    _validate_split(X_test, y_test, "Test")

    if len(X_train) + len(X_test) == 0:
        raise ValueError("The train/test split must contain at least one sample.")

    try:
        X = torch.cat((X_train.detach().cpu(), X_test.detach().cpu()), dim=0)
        y = torch.cat((y_train.detach().cpu(), y_test.detach().cpu()), dim=0)
    except RuntimeError as error:
        raise ValueError("Training and test tensors must have compatible shapes and dtypes.") from error

    membership = torch.cat(
        (
            torch.ones(len(X_train), dtype=torch.bool),
            torch.zeros(len(X_test), dtype=torch.bool),
        )
    )
    return MIADataset(ArrowDataset.from_dict({"x": X, "y": y, "membership": membership}))


def make_dataloader_torch(
    batch_size: int = FULL_DATASET_BATCH_SIZE,
) -> TorchDataloaderBuilder:
    """Create a PyTorch-compatible dataloader builder.

    Parameters
    ----------
    batch_size : int, default=-1
        Number of samples per batch. ``-1`` loads the entire dataset as one
        batch.

    Returns
    -------
    TorchDataloaderBuilder
        A builder yielding ``(X, y)`` tensor tuples in dataset order.

    Raises
    ------
    ValueError
        If ``batch_size`` is neither ``-1`` nor a positive integer.
    """

    if batch_size != FULL_DATASET_BATCH_SIZE and batch_size <= 0:
        raise ValueError("batch_size must be -1 or a positive integer.")

    def dataloader_builder(dataset: MIADataset) -> DataLoader[TorchBatch]:
        effective_batch_size = len(dataset) if batch_size == FULL_DATASET_BATCH_SIZE else batch_size
        if effective_batch_size == 0:
            raise ValueError("Cannot build a dataloader for an empty dataset.")

        def collate(batch: list[dict]) -> TorchBatch:
            X_batch = torch.stack([torch.as_tensor(item["x"]) for item in batch])
            y_batch = torch.stack([torch.as_tensor(item["y"]) for item in batch])
            return X_batch, y_batch

        return DataLoader(
            dataset.huggingface_dataset,  # type: ignore[arg-type]
            batch_size=effective_batch_size,
            shuffle=False,
            drop_last=False,
            collate_fn=collate,
        )

    return dataloader_builder


def make_torch_mia_inputs(
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    X_test: torch.Tensor,
    y_test: torch.Tensor,
    batch_size: int = FULL_DATASET_BATCH_SIZE,
) -> tuple[MIADataset, TorchDataloaderBuilder]:
    """Build both PANAME inputs needed for a PyTorch MIA workflow.

    Returns
    -------
    tuple[MIADataset, TorchDataloaderBuilder]
        The membership-labelled dataset and its dataloader builder.
    """

    dataset = make_mia_dataset_torch(X_train, y_train, X_test, y_test)
    dataloader = make_dataloader_torch(batch_size=batch_size)
    return dataset, dataloader
