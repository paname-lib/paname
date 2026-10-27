# SPDX-FileCopyrightText: 2026 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Seed propagation and RNG isolation on small, offline inputs."""

import random
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from datasets import Dataset
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import TensorDataset

from paname.extraction_techniques.mia.attack_model import DirectAttackModelMIA
from paname.extraction_techniques.mia.hop_skip_jump import MultiTargetHSJA
from paname.extraction_techniques.mia.noise_label_only import NoiseLabelOnlyMIA
from paname.extraction_techniques.mia.shadow_models.attacks.rmia import RMIA
from paname.io.dataset import DataloaderBuilder, MIADataset
from paname.io.huggingface import make_mia_inputs_huggingface
from paname.io.sklearn import make_sklearn_mia_inputs
from paname.io.torch import make_torch_mia_inputs
from paname.perturbators.gaussian import ScikitGaussianNoisePerturbator, TorchGaussianNoisePerturbator
from paname.signal_extraction.extractors import LogitsExtractor


@pytest.fixture
def global_rng_unchanged():
    """Check isolation without imposing a global seed on the code under test."""
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    torch_state = torch.get_rng_state().clone()
    yield
    assert random.getstate() == python_state
    current_numpy = np.random.get_state()
    np.testing.assert_equal(current_numpy, numpy_state)
    assert torch.equal(torch.get_rng_state(), torch_state)


@pytest.mark.parametrize("backend", ["numpy", "torch"])
@pytest.mark.parametrize("seed", [None, 0, 1234])
def test_perturbator_reset_replays_local_stream(backend, seed, global_rng_unchanged):
    del global_rng_unchanged
    batch: Any
    if backend == "numpy":
        perturbator = ScikitGaussianNoisePerturbator(seed=seed)
        batch = (np.zeros((16, 4)), np.zeros(16))
    else:
        perturbator = TorchGaussianNoisePerturbator(seed=seed)
        batch = (torch.zeros(16, 4, dtype=torch.float64), torch.zeros(16))
    first = np.asarray(perturbator.perturbate(batch).perturbations[0][0])
    second = np.asarray(perturbator.perturbate(batch).perturbations[0][0])
    assert not np.array_equal(first, second)
    perturbator.reset_seed(seed)
    replay = np.asarray(perturbator.perturbate(batch).perturbations[0][0])
    if seed is not None:
        np.testing.assert_array_equal(first, replay)
    else:
        assert not np.array_equal(first, replay)


@pytest.mark.parametrize("backend", ["huggingface", "sklearn", "torch"])
@pytest.mark.parametrize("seed", [None, 0, 1234])
def test_loader_preserves_order_and_global_rng(backend, seed, global_rng_unchanged):
    del global_rng_unchanged
    builder: DataloaderBuilder[Any]
    if backend == "huggingface":
        dataset, builder = make_mia_inputs_huggingface(Dataset.from_dict({"x": [1, 2, 3]}), batch_size=2, seed=seed)
    elif backend == "sklearn":
        dataset, builder = make_sklearn_mia_inputs([[1], [2], [3]], [0, 0, 0], batch_size=2, seed=seed)
    else:
        dataset, builder = make_torch_mia_inputs(
            TensorDataset(torch.tensor([[1], [2], [3]]), torch.zeros(3)), batch_size=2, seed=seed
        )
    for _ in range(2):
        values = [
            item
            for batch in builder(dataset)
            for item in (batch["x"].tolist() if backend == "huggingface" else batch[0].reshape(-1).tolist())
        ]
        assert values == [1, 2, 3]


class _ThresholdWrapper:
    def get_logits(self, batch):
        return np.asarray(batch[0])

    def get_predicted_labels(self, batch):
        return (np.asarray(batch[0]).reshape(len(batch[0]), -1).sum(axis=1) > 0).astype(int)

    def get_true_labels(self, batch):
        return np.asarray(batch[1])


def test_noise_mia_overrides_an_already_used_perturbator(global_rng_unchanged):
    del global_rng_unchanged
    batch = (np.zeros((64, 4)), np.zeros(64, dtype=int))

    def scores(seed):
        perturbator = ScikitGaussianNoisePerturbator(seed=999)
        perturbator.perturbate(batch)
        mia = NoiseLabelOnlyMIA(_ThresholdWrapper(), perturbator, num_perturb=32, seed=seed)
        dataset, builder = make_sklearn_mia_inputs(*batch)
        return mia.compute_mia_score(dataset, builder)

    np.testing.assert_array_equal(scores(0), scores(0))
    assert not np.array_equal(scores(0), scores(1))


def test_direct_attack_seeds_nested_classifier_without_mutating_blueprint(global_rng_unchanged):
    del global_rng_unchanged
    rng = np.random.default_rng(5)
    dataset = MIADataset(Dataset.from_dict({"x": rng.normal(size=(80, 4)), "y": [0] * 80, "membership": [0, 1] * 40}))
    blueprint = Pipeline([("scale", StandardScaler()), ("forest", RandomForestClassifier(n_estimators=5, max_depth=2))])

    def scores(seed):
        mia = DirectAttackModelMIA(_ThresholdWrapper(), LogitsExtractor(), blueprint, seed=seed)
        _, builder = make_sklearn_mia_inputs([[0.0]], [0])
        mia.fit_mia(dataset, builder)
        return mia.compute_mia_score(dataset, builder)

    np.testing.assert_array_equal(scores(0), scores(0))
    assert not np.array_equal(scores(0), scores(1))
    assert blueprint.get_params()["forest__random_state"] is None
    assert not hasattr(blueprint["forest"], "estimators_")


def test_rmia_subsamples_are_seeded_in_both_workflows(global_rng_unchanged):
    del global_rng_unchanged
    n = 64
    rng = np.random.default_rng(12)
    target = rng.normal(size=(n, 2))
    shadows = (np.zeros((n, 2)), np.ones((n, 2)))
    labels = np.zeros(n, dtype=int)
    dataset = MIADataset(Dataset.from_dict({"membership": [0, 1] * (n // 2)}))
    pool = Mock(n_shadow=2)
    pool.assert_same_training_dataset_size = Mock()
    pool.resampling_details.membership_masks_array = np.array([[True, False] * (n // 2), [False, True] * (n // 2)])

    def run(seed, transductive):
        mia = RMIA(_ThresholdWrapper(), pool, seed=seed, z_sample_fraction=0.25, gamma=1.0)
        mia._acquire_signals = Mock(return_value=(target, shadows, labels))
        if transductive:
            return mia.fit_compute_mia_score(dataset, Mock())
        mia.fit_mia(dataset, Mock())
        return mia.compute_mia_score(dataset, Mock())

    for transductive in (False, True):
        np.testing.assert_array_equal(run(0, transductive), run(0, transductive))
        assert not np.array_equal(run(0, transductive), run(1, transductive))


def test_rmia_legacy_random_state_alias():
    with pytest.warns(DeprecationWarning, match="random_state"):
        mia = RMIA(_ThresholdWrapper(), Mock(), random_state=0)
    assert mia.seed == 0
    with pytest.raises(ValueError, match="Pass only 'seed'"):
        RMIA(_ThresholdWrapper(), Mock(), seed=0, random_state=1)


def test_hsja_same_seed_scores_and_different_seed_effect(global_rng_unchanged):
    del global_rng_unchanged
    wrapper = _ThresholdWrapper()
    batch = (torch.full((1, 1, 2, 2), -0.5), torch.tensor([0]))
    calibration = MIADataset(Dataset.from_dict({"membership": [False, True]}))

    def score(seed):
        mia = MultiTargetHSJA(
            wrapper,
            n_classes=2,
            n_iter=2,
            device="cpu",
            seed=seed,
            initial_num_evals=16,
            max_num_evals=32,
            n_binary_search_steps=8,
        )
        mia.fit_mia(calibration, lambda dataset: [(torch.cat([batch[0], -batch[0]]), torch.tensor([0, 1]))])
        return mia.compute_sample_mia_score(batch)

    np.testing.assert_array_equal(score(0), score(0))
    assert not np.array_equal(score(0), score(1))
