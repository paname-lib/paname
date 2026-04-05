# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

from typing import Any, Sequence

import numpy as np
from datasets import Dataset as ArrowDataset
from datasets import concatenate_datasets
from torch.utils.data import DataLoader

from paname.io.dataset import MIADataset


ScikitBatch = tuple[np.ndarray, np.ndarray]
BatchLoss = Sequence[float]
FULL_DATASET_BATCH_SIZE = -1


def sklearn_dataloader_builder(
    dataset: MIADataset,
    batch_size: int = FULL_DATASET_BATCH_SIZE,
    shuffle: bool = False,
    drop_last: bool = False,
) -> DataLoader:
    """Build a scikit-compatible dataloader.

    `FULL_DATASET_BATCH_SIZE`=-1 is default behavior of loading the whole
    dataset in a single batch, which is more consistent with sklearn use-cases.
    """

    if batch_size == FULL_DATASET_BATCH_SIZE:
        batch_size = len(dataset)

    def collate(batch: Any) -> ScikitBatch:
        x_batch = np.array([item["x"] for item in batch])
        y_batch = np.array([item["y"] for item in batch])
        return x_batch, y_batch

    arrow_ds = dataset.huggingface_dataset
    return DataLoader(
        arrow_ds,  # type: ignore
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        collate_fn=collate,
    )


def build_mia_dataset_from_x_y(X: np.ndarray, y: np.ndarray, n_samples: int, n_members: int):
    membership = [1] * n_members + [0] * (n_samples - n_members)

    dataset = ArrowDataset.from_dict({"x": X, "y": y})
    # Add the membership information and build the MIADataset
    dataset = dataset.add_column("membership", membership)
    dataset = MIADataset(dataset)
    return dataset


def build_uniform_membership_mia_dataset(X: np.ndarray, y: np.ndarray, membership_value: int):
    dataset = ArrowDataset.from_dict({"x": X, "y": y})
    membership = [membership_value] * len(X)
    dataset = dataset.add_column("membership", membership)
    return MIADataset(dataset)


def get_x_y_from_mia_dataset(mia_dataset: MIADataset):
    X = np.stack(mia_dataset.huggingface_dataset.with_format("numpy")["x"])
    y = np.stack(mia_dataset.huggingface_dataset.with_format("numpy")["y"])
    return X, y


def _build_offline_population_and_audit(whole_dataset: MIADataset) -> tuple[MIADataset, MIADataset]:
    dataset_members = MIADataset(whole_dataset.huggingface_dataset.filter(lambda x: x["membership"] == 1))
    dataset_nonmembers = MIADataset(whole_dataset.huggingface_dataset.filter(lambda x: x["membership"] == 0))
    n_nonmembers = len(dataset_nonmembers)
    n_pop = n_nonmembers // 2
    dataset_population = MIADataset(dataset_nonmembers.huggingface_dataset.select(range(n_pop)))
    dataset_audit_nonmembers = MIADataset(dataset_nonmembers.huggingface_dataset.select(range(n_pop, n_nonmembers)))
    dataset_audit = MIADataset(
        concatenate_datasets([dataset_members.huggingface_dataset, dataset_audit_nonmembers.huggingface_dataset])
    )
    return dataset_population, dataset_audit
