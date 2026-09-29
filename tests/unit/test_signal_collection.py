# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Tests for :func:`collect_signals` (Task 2.1)."""

import numpy as np
import pytest

from paname.extraction_techniques.mia.lira import LiRA
from paname.extraction_techniques.mia.loss import LossMIA
from paname.extraction_techniques.mia.neighborhood import NeighborhoodMIA
from paname.extraction_techniques.mia.noise_label_only import NoiseLabelOnlyMIA
from paname.extraction_techniques.mia.reference_based import ReferenceBasedMIA
from paname.signal_extraction.collection import collect_signals


class FakeWrapper:
    """Minimal deterministic wrapper implementing every get_* used in these tests."""

    def __init__(self, loss_value=np.array([0.5, 2.0], dtype=np.float32)):
        self._loss = np.asarray(loss_value, dtype=np.float32)
        n = self._loss.shape[0]
        self._logits = np.array([[1.0, 0.0], [0.0, 1.0]] * (n // 2) + [[1.0, 0.0]] * (n % 2), dtype=np.float32)[:n]
        self._labels = np.arange(n, dtype=np.int64) % 2

    def get_loss(self, batch):
        return self._loss

    def get_logits(self, batch):
        return np.asarray(self._logits, dtype=np.float32)

    def get_true_labels(self, batch):
        return self._labels

    def get_causal_logprobs(self, batch):
        return [np.asarray(self._loss, dtype=np.float32)]


class FakePool:
    """Minimal shadow pool providing n_shadow and get_signals (duck-typed)."""

    def __init__(self, n_shadow=4):
        self._n_shadow = n_shadow

    @property
    def n_shadow(self):
        return self._n_shadow

    def get_signals(self, dataset, dataloader_factory, signal_extractor):
        n = len(dataset)
        rng = np.random.default_rng(0)
        # (n_shadow, n_samples, n_classes)
        return rng.normal(size=(self._n_shadow, n, 2)).astype(np.float32)

    def assert_same_training_dataset_size(self, dataset):
        pass


class FakeDS:
    def __init__(self, n=2):
        self._n = n

    def __len__(self):
        return self._n

    def __getitem__(self, i):
        return {"x": np.array([1.0, 2.0], dtype=np.float32)}


class FakeBuilder:
    def __call__(self, dataset):
        return [{"x": np.array([1.0, 2.0], dtype=np.float32)}]


@pytest.fixture
def dataset():
    return FakeDS()


@pytest.fixture
def builder():
    return FakeBuilder()


def test_collect_loss_signal(dataset, builder):
    mia = LossMIA(FakeWrapper())

    signals = collect_signals(mia, dataset, builder)

    assert set(signals) == {"loss"}
    loss = signals["loss"]
    assert loss.shape == (len(dataset),)
    np.testing.assert_allclose(loss, [0.5, 2.0])


def test_collect_reference_based_target_and_reference(dataset, builder):
    target = FakeWrapper(loss_value=[0.5, 2.0])
    reference = FakeWrapper(loss_value=[1.5, 1.0])
    mia = ReferenceBasedMIA(target, reference)

    signals = collect_signals(mia, dataset, builder)

    assert set(signals) == {"target_loss", "reference_loss"}
    # Prove the roles are not swapped: values differ and match the right wrapper.
    np.testing.assert_allclose(signals["target_loss"], [0.5, 2.0])
    np.testing.assert_allclose(signals["reference_loss"], [1.5, 1.0])


def test_collect_reference_based_missing_reference_raises_value_error(dataset, builder):
    mia = ReferenceBasedMIA(FakeWrapper(), None)

    with pytest.raises(ValueError, match="reference"):
        collect_signals(mia, dataset, builder)


def test_collect_lira_shadow_logits_shape(dataset, builder):
    pool = FakePool(n_shadow=4)
    mia = LiRA(FakeWrapper(), pool, online=False)

    signals = collect_signals(mia, dataset, builder)

    assert set(signals) == {"target_logits", "shadow_logits", "labels"}
    assert signals["target_logits"].shape == (len(dataset), 2)
    assert signals["shadow_logits"].shape == (4, len(dataset), 2)
    assert signals["labels"].shape == (len(dataset),)


@pytest.mark.parametrize(
    "mia, offending_key",
    [
        (NeighborhoodMIA(FakeWrapper(), custom_neighbor_generator=object()), "neighbor_losses"),
        (
            NoiseLabelOnlyMIA(FakeWrapper(), perturbation_estimator=object()),
            "perturbed_predicted_labels",
        ),
    ],
)
def test_collect_rejects_mia_generated_datasets(mia, offending_key, dataset, builder):
    with pytest.raises(NotImplementedError, match=offending_key):
        collect_signals(mia, dataset, builder)
