# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Unit tests for reconstruction metrics."""

from typing import Any

import datasets
import numpy as np
import pytest
from torch.utils.data import DataLoader

from paname.io.dataset import MIADataset
from paname.metrics.reconstruction import ReconstructionResult


def make_mia_dataset(n_samples: int, membership: list[int]) -> MIADataset:
    ds = datasets.Dataset.from_dict(
        {
            "text": ["hello"] * n_samples,
            "membership": membership,
        }
    )
    return MIADataset(ds=ds)


@pytest.fixture(name="dummy_dataloader_builder")
def dummy_dataloader_builder_fixture():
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
def reconstruction_datasets_fixture():
    reconstructed = make_mia_dataset(n_samples=4, membership=[0] * 4)
    ground_truth = make_mia_dataset(n_samples=3, membership=[1] * 3)
    return reconstructed, ground_truth


def make_reconstruction_result(
    reconstructed,
    ground_truth,
    dataloader_builder,
    dist_fn,
    threshold=0.5,
) -> ReconstructionResult:
    scores = [0.0] * len(reconstructed)
    return ReconstructionResult(
        ground_truth_dataset=ground_truth,
        reconstructed_dataset=reconstructed,
        dataloader_builder=dataloader_builder,
        distance_fn=dist_fn,
        threshold=threshold,
        scores=scores,
        metrics={},  # skip metric computation in unit tests
    )


def test_is_sufficiently_close_all_close(reconstruction_datasets, dummy_dataloader_builder):
    """All reconstructed samples are close to at least one ground truth sample."""
    reconstructed, ground_truth = reconstruction_datasets

    def dist_fn(a, b):
        return np.zeros((len(a["text"]), len(b["text"])))

    result = make_reconstruction_result(reconstructed, ground_truth, dummy_dataloader_builder, dist_fn)

    assert result.membership == [True, True, True, True]


def test_is_sufficiently_close_none_close(reconstruction_datasets, dummy_dataloader_builder):
    """No reconstructed sample is close to any ground truth sample."""
    reconstructed, ground_truth = reconstruction_datasets

    def dist_fn(a, b):
        return np.full((len(a["text"]), len(b["text"])), 999.0)

    result = make_reconstruction_result(reconstructed, ground_truth, dummy_dataloader_builder, dist_fn)

    assert result.membership == [False, False, False, False]


def test_is_sufficiently_close_at_threshold(reconstruction_datasets, dummy_dataloader_builder):
    """Samples exactly at the threshold are considered close (<=)."""
    reconstructed, ground_truth = reconstruction_datasets

    def dist_fn(a, b):
        return np.full((len(a["text"]), len(b["text"])), 0.5)

    result = make_reconstruction_result(reconstructed, ground_truth, dummy_dataloader_builder, dist_fn)

    assert result.membership == [True, True, True, True]


def test_is_sufficiently_close_mixed(reconstruction_datasets, dummy_dataloader_builder):
    """Some reconstructed samples are close, others are not."""
    reconstructed, ground_truth = reconstruction_datasets
    call_count = 0

    def dist_fn(a, b):
        nonlocal call_count
        distances = np.full((len(a["text"]), len(b["text"])), 999.0)
        if call_count % 2 == 0:
            distances[0, :] = 0.0
        call_count += 1
        return distances

    result = make_reconstruction_result(reconstructed, ground_truth, dummy_dataloader_builder, dist_fn)

    assert isinstance(result.membership, list)
    assert all(isinstance(v, bool) for v in result.membership)
    assert len(result.membership) == len(reconstructed)
