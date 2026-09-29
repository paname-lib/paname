# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Equivalence tests (Task 2.2): collect + score-from-signals == direct batch scoring.

Proves the signal-only refactor did not change any mathematical expression:
for each MIA, ``mia.compute_mia_score_from_signals(**collect_signals(mia, ds, b))``
must equal ``mia.compute_mia_score(ds, b)`` to floating-point precision.
"""

import copy

import numpy as np
import pytest
import torch

from paname.extraction_techniques.mia.lira import LiRA
from paname.extraction_techniques.mia.loss import LossMIA
from paname.extraction_techniques.mia.min_k_prob import MinKProbMIA
from paname.extraction_techniques.mia.perplexity import PerplexityMIA
from paname.extraction_techniques.mia.reference_based import ReferenceBasedMIA
from paname.extraction_techniques.mia.rmia import RMIA
from paname.extraction_techniques.mia.zlib import ZlibMIA
from paname.signal_extraction.collection import collect_signals

N_SHADOW = 4
N_CLASSES = 2


class FakeWrapper:
    """Deterministic wrapper deriving every get_* from the batch content."""

    def get_loss(self, batch):
        return np.asarray(batch["x"].sum(axis=1), dtype=np.float32)

    def get_logits(self, batch):
        n = batch["x"].shape[0]
        return np.tile(np.array([1.0, 0.0], dtype=np.float32), (n, 1))

    def get_true_labels(self, batch):
        return np.arange(batch["x"].shape[0], dtype=np.int64) % N_CLASSES

    def get_causal_logprobs(self, batch):
        # One 1D array of per-token logprobs per sample in the batch.
        return [np.array([-1.0, -2.0, -3.0], dtype=np.float32)] * batch["x"].shape[0]


class FakePool:
    """Deterministic duck-typed shadow pool."""

    @property
    def n_shadow(self):
        return N_SHADOW

    def get_signals(self, dataset, dataloader_factory, signal_extractor):
        n = len(dataset)
        rng = np.random.default_rng(0)
        return rng.normal(size=(N_SHADOW, n, N_CLASSES)).astype(np.float32)

    def assert_same_training_dataset_size(self, dataset):
        pass


class _IndexOnlyDS(torch.utils.data.Dataset):
    """Emits sample indices; a collate_fn turns them into the dict batch the wrappers expect."""

    def __init__(self, n):
        self._n = n

    def __len__(self):
        return self._n

    def __getitem__(self, i):
        return i


def _collate(indices):
    # A single batch holding all samples; text is threaded through for Zlib.
    n = len(indices)
    return {
        "x": np.arange(n, dtype=np.float32).reshape(n, 1),
        "text": ["sample text"] * n,
    }


class FakeDS:
    def __init__(self, n):
        self._n = n

    def __len__(self):
        return self._n

    def __getitem__(self, i):
        return i


class FakeBuilder:
    """Returns a single-batch deterministic PyTorch DataLoader over the fake dataset."""

    def __call__(self, dataset):
        return torch.utils.data.DataLoader(
            _IndexOnlyDS(len(dataset)),
            batch_size=len(dataset),
            shuffle=False,
            drop_last=False,
            collate_fn=_collate,
        )


@pytest.fixture
def builder():
    return FakeBuilder()


@pytest.fixture
def population():
    return FakeDS(8)


@pytest.fixture
def audit():
    return FakeDS(6)


@pytest.fixture(params=[0, 1, 2, 3, 4, 5, 6], ids=["loss", "perplexity", "min_k_prob", "zlib", "reference_based", "lira", "rmia"])
def mia(population, builder, request):
    mias = [
        LossMIA(FakeWrapper()),
        PerplexityMIA(FakeWrapper()),
        MinKProbMIA(FakeWrapper(), k=50),
        ZlibMIA(FakeWrapper()),
        ReferenceBasedMIA(FakeWrapper(), FakeWrapper()),
        LiRA(FakeWrapper(), FakePool(), online=False),
        RMIA(FakeWrapper(), FakePool(), online=False),
    ]
    instance = mias[request.param]
    if instance.requires_fitting:
        instance.fit_mia(population, builder)
    return instance


def test_from_signals_matches_direct_score(mia, audit, builder):
    direct = mia.compute_mia_score(audit, builder)
    signals = collect_signals(mia, audit, builder)
    from_signals = mia.compute_mia_score_from_signals(**signals)

    assert direct.shape == from_signals.shape, type(mia).__name__
    np.testing.assert_allclose(from_signals, direct, rtol=1e-12, atol=0)


def test_scoring_from_signals_does_not_mutate_inputs(audit, builder):
    mia = LossMIA(FakeWrapper())
    signals = collect_signals(mia, audit, builder)
    original = copy.deepcopy(signals)

    mia.compute_mia_score_from_signals(**signals)

    np.testing.assert_array_equal(signals["loss"], original["loss"])
