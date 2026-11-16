# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

# pylint: disable=redefined-outer-name

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest
from datasets import Dataset as ArrowDataset

from paname.extraction_techniques.mia.shadow_models.pools.base import (
    AbstractShadowModelPool,
    ResamplingDetails,
)
from paname.io.dataset import DataLoader, PanameDataset
from paname.signal_extraction.extractors import LossExtractor, SignalExtractor
from paname.utils.resampling import indices_to_mask, resampling_indices_strict_half


########################################################################
######### Shadow Model Pool Resampling Details
########################################################################


def _build_balanced_masks_half(n_models: int, n_samples: int) -> list[list[bool]]:
    """Build masks where each sample appears in exactly n_models // 2 models."""
    np.random.seed(0)
    indices_list = resampling_indices_strict_half(n_models, n_samples)
    return [indices_to_mask(idx, n_samples) for idx in indices_list]


class TestResamplingDetails:
    """Tests for ResamplingDetails pydantic validation."""

    def test_valid_construction(self):
        masks = _build_balanced_masks_half(n_models=6, n_samples=20)
        resampling_details = ResamplingDetails(membership_masks=masks)
        assert resampling_details.n_shadow == 6
        assert resampling_details.population_dataset_size == 20

    def test_membership_masks_array_shape(self):
        masks = _build_balanced_masks_half(n_models=4, n_samples=10)
        resampling_details = ResamplingDetails(membership_masks=masks)
        arr = resampling_details.membership_masks_array
        assert arr.shape == (4, 10)
        assert arr.dtype == bool

    def test_empty_masks_raises(self):
        with pytest.raises(ValueError, match="No membership masks"):
            ResamplingDetails(membership_masks=[])

    def test_inconsistent_mask_lengths_raises(self):
        masks = [[True, False, True], [True, False]]
        with pytest.raises(ValueError, match="expected same size"):
            ResamplingDetails(membership_masks=masks)

    def test_unbalanced_resampling_raises(self):
        """Masks where all samples are in all models violates HALF resampling."""
        n_models = 4
        n_samples = 10
        masks = [[True] * n_samples for _ in range(n_models)]
        with pytest.raises(ValueError, match="Unbalanced resampling"):
            ResamplingDetails(membership_masks=masks)

    def test_all_out_raises(self):
        """Masks where no sample is in any model also violates HALF."""
        n_models = 4
        n_samples = 10
        masks = [[False] * n_samples for _ in range(n_models)]
        with pytest.raises(ValueError, match="Unbalanced resampling"):
            ResamplingDetails(membership_masks=masks)


def test_shadow_resampling_is_seeded_and_reproducible():
    indices_a = resampling_indices_strict_half(6, 40, seed=42)
    indices_b = resampling_indices_strict_half(6, 40, seed=42)
    indices_c = resampling_indices_strict_half(6, 40, seed=43)

    assert indices_a == indices_b
    assert indices_a != indices_c


########################################################################
######### Shadow Model Pool
########################################################################

N_MODELS = 4
N_SAMPLES = 20


@dataclass
class FakeShadowModelPool(AbstractShadowModelPool):
    """Fake pool, generates signals randomly for each shadow model query."""

    def get_model_signals(self, i: int, dataloader: Iterable, signal_extractor: SignalExtractor) -> np.ndarray:
        n_samples = 0
        for batch in dataloader:
            n_samples += len(batch["x"])

        rng = np.random.default_rng(i)
        return rng.standard_normal(n_samples)


@pytest.fixture
def mia_dataset_20():
    """PanameDataset with 20 samples for shadow model pool tests."""
    ds = ArrowDataset.from_dict({"x": list(range(20)), "membership": [True] * 20})
    return PanameDataset(ds)


@pytest.fixture
def fake_shadow_pool():
    """FakeShadowModelPool with scalar signals (4 models, 20 samples)."""
    masks = _build_balanced_masks_half(N_MODELS, N_SAMPLES)
    resampling_details = ResamplingDetails(membership_masks=masks)
    return FakeShadowModelPool(resampling_details=resampling_details)


@pytest.fixture
def dummy_dataloader_builder():
    """Returns a deterministic dataloader builder (PyTorch)."""

    def _build(
        dataset: PanameDataset, batch_size: int = 1, shuffle: bool = False, drop_last: bool = False
    ) -> DataLoader:

        def collate(batch: Any) -> dict[str, np.ndarray]:
            x_batch = np.array([item["x"] for item in batch])
            return {"x": x_batch}

        arrow_ds = dataset.ds
        return DataLoader(
            arrow_ds,  # type: ignore
            batch_size=batch_size,
            shuffle=shuffle,
            drop_last=drop_last,
            collate_fn=collate,
        )

    return _build


class TestAbstractShadowModelPool:
    def test_assert_same_training_dataset_size_passes(self, fake_shadow_pool, mia_dataset_20):
        fake_shadow_pool.assert_same_training_dataset_size(mia_dataset_20)

    def test_assert_same_training_dataset_size_mismatch_raises(self, fake_shadow_pool):
        wrong_dataset = PanameDataset(ArrowDataset.from_dict({"x": list(range(25)), "membership": [True] * 25}))
        with pytest.raises(ValueError, match="Dataset size mismatch"):
            fake_shadow_pool.assert_same_training_dataset_size(wrong_dataset)

    def test_get_signals_returns_correct_shape(self, fake_shadow_pool, mia_dataset_20, dummy_dataloader_builder):
        """Tests the per-model tuple logic in get_signals."""
        signals = fake_shadow_pool.get_signals(mia_dataset_20, dummy_dataloader_builder, "Loss")
        assert len(signals) == N_MODELS
        assert all(signal.shape == (N_SAMPLES,) for signal in signals)

    def test_get_signals_length_mismatch_raises(self, mia_dataset_20, dummy_dataloader_builder):
        """Tests if length of signal output does not match dataset size.
        In this case it probably indicates an inconsistency in the dataloader builder logic.
        """
        masks = _build_balanced_masks_half(N_MODELS, N_SAMPLES)
        resampling_details = ResamplingDetails(membership_masks=masks)

        @dataclass
        class BadPool(AbstractShadowModelPool):
            resampling_details: ResamplingDetails

            def get_model_signals(self, i, dataloader, signal_extractor) -> np.ndarray:
                return np.zeros(self.population_dataset_size + 1)  # wrong length

        pool = BadPool(resampling_details=resampling_details)
        with pytest.raises(ValueError, match="Signal length mismatch"):
            loss_extractor = LossExtractor()
            pool.get_signals(mia_dataset_20, dummy_dataloader_builder, loss_extractor)
