# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

from typing import Any

import numpy as np
from datasets import Dataset as ArrowDataset
from datasets import concatenate_datasets
from torch.utils.data import DataLoader

from paname.io.dataset import MIADataset


ScikitBatch = tuple[np.ndarray, np.ndarray]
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


def get_x_y_from_mia_dataset(mia_dataset: MIADataset):
    X = np.stack(mia_dataset.huggingface_dataset.with_format("numpy")["x"])
    y = np.stack(mia_dataset.huggingface_dataset.with_format("numpy")["y"])
    return X, y


def _build_offline_calibration_and_audit(whole_dataset: MIADataset) -> tuple[MIADataset, MIADataset]:
    """Build the offline calibration and audit datasets from the whole dataset.

    For now, the calibration dataset is built by taking half of the non-members, and the audit dataset
    is built by concatenating the members and the other half of the non-members.

    NOTE: With a simple AttackModelMIA without shadow models, we could change the split, as
    we need in (members) samples in the calibration set to train the attack model too. Then
    it could be 50/50 split in each calibration and audit datasets.
    """

    dataset_members = MIADataset(whole_dataset.huggingface_dataset.filter(lambda x: x["membership"] == 1))
    dataset_nonmembers = MIADataset(whole_dataset.huggingface_dataset.filter(lambda x: x["membership"] == 0))
    n_members = len(dataset_members)
    n_nonmembers = len(dataset_nonmembers)

    # First half of both members and non-members for calibration
    dataset_calibration = MIADataset(
        concatenate_datasets(
            [
                dataset_members.huggingface_dataset.select(range(n_members // 2)),
                dataset_nonmembers.huggingface_dataset.select(range(n_nonmembers // 2)),
            ]
        )
    )

    # Second half of both members and non-members for audit
    dataset_audit = MIADataset(
        concatenate_datasets(
            [
                dataset_members.huggingface_dataset.select(range(n_members // 2, n_members)),
                dataset_nonmembers.huggingface_dataset.select(range(n_nonmembers // 2, n_nonmembers)),
            ]
        )
    )

    return dataset_calibration, dataset_audit
