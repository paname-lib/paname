# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

import numpy as np
import pytest
from paname.metrics.reconstruction import ReconstructionResult
from typing import Any
from collections.abc import Iterable
from paname.io.dataset import DataloaderBuilder, MIADataset
from torch.utils.data import DataLoader


import datasets

def make_mia_dataset(n_samples: int, membership: list[int]) -> MIADataset:
    ds = datasets.Dataset.from_dict({
        "text": ["hello"] * n_samples,
        "membership": membership,
    })
    return MIADataset(ds=ds)

@pytest.fixture
def dummy_dataloader_builder():
    """Returns a deterministic dataloader builder (PyTorch)."""
    def _build(dataset: MIADataset) -> DataLoader:
        def collate(batch: Any) -> dict[str, np.ndarray]:
            text_batch = np.array([item["text"] for item in batch])
            return {"text": text_batch}
        arrow_ds = dataset.huggingface_dataset
        return DataLoader(
            arrow_ds,  # type: ignore
            batch_size=2,
            shuffle=False,
            drop_last=False,
            collate_fn=collate,
        )
    return _build

@pytest.fixture(name="reconstruction_datasets")
def fixture_reconstruction_datasets():
    reconstructed = make_mia_dataset(n_samples=4, membership=[0] * 4)
    ground_truth = make_mia_dataset(n_samples=3, membership=[1] * 3)
    return reconstructed, ground_truth


def test_is_sufficiently_close_all_close(reconstruction_datasets,dummy_dataloader_builder):
    """All reconstructed samples are close to at least one ground truth sample."""
    reconstructed, ground_truth = reconstruction_datasets

    # dist_fn returns shape (n_reconstructed, n_ground_truth), all distances = 0.0
    dist_fn = lambda a, b: np.zeros((len(a["text"]), len(b["text"])))

    result = ReconstructionResult._is_sufficiently_close_to_members(
        reconstructed, ground_truth, dummy_dataloader_builder,dist_fn, threshold=0.5
    )
    print (result)
    assert result == [True, True, True, True]


def test_is_sufficiently_close_none_close(reconstruction_datasets,dummy_dataloader_builder):
    """No reconstructed sample is close to any ground truth sample."""
    reconstructed, ground_truth = reconstruction_datasets

    # dist_fn returns large distances
    dist_fn = lambda a, b: np.full((len(a), len(b)), 999.0)

    result = ReconstructionResult._is_sufficiently_close_to_members(
        reconstructed, ground_truth, dummy_dataloader_builder, dist_fn, threshold=0.5
    )

    assert result == [False, False, False, False]


def test_is_sufficiently_close_at_threshold(reconstruction_datasets,dummy_dataloader_builder):
    """Samples exactly at the threshold are considered close (<=)."""
    reconstructed, ground_truth = reconstruction_datasets

    dist_fn = lambda a, b: np.full((len(a), len(b)), 0.5)

    result = ReconstructionResult._is_sufficiently_close_to_members(
        reconstructed, ground_truth, dummy_dataloader_builder, dist_fn, threshold=0.5
    )

    assert result == [True, True, True, True]


def test_is_sufficiently_close_mixed(reconstruction_datasets,dummy_dataloader_builder):
    """Some reconstructed samples are close, others are not."""
    reconstructed, ground_truth = reconstruction_datasets

    call_count = 0

    def dist_fn(a, b):
        nonlocal call_count
        # Alternate between close and far batches depending on call count
        distances = np.full((len(a), len(b)), 999.0)
        if call_count % 2 == 0:
            distances[0, :] = 0.0  # first sample in batch is close
        call_count += 1
        return distances

    result = ReconstructionResult._is_sufficiently_close_to_members(
        reconstructed, ground_truth, dummy_dataloader_builder, dist_fn, threshold=0.5
    )

    assert isinstance(result, list)
    assert all(isinstance(v, bool) for v in result)
    assert len(result) == len(reconstructed)