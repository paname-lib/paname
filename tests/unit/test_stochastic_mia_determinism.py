# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Reproducibility contracts for every stochastic MIA implementation."""

from types import MethodType

import numpy as np
import pytest
from datasets import Dataset

from paname.extraction_techniques.mia.hop_skip_jump import MultiTargetHSJA
from paname.extraction_techniques.mia.neighborhood import NeighborhoodMIA
from paname.extraction_techniques.mia.noise_label_only import NoiseLabelOnlyMIA
from paname.extraction_techniques.mia.rmia import RMIA
from paname.extraction_techniques.mia.shadow_models.base import ResamplingDetails
from paname.extraction_techniques.mia.shokri2017 import DirectAttackModelMIA, ShadowAttackModelMIA
from paname.io.dataset import MIADataset
from paname.perturbators.base import AbstractPerturbator
from paname.perturbators.gaussian import ScikitGaussianNoisePerturbator
from paname.perturbators.hsja_perturbation import HopSkipJumpPerturbator
from paname.signal_extraction.extractors import LogitsExtractor


class _NumericWrapper:
    def get_logits(self, batch):
        return np.asarray(batch[0])

    def get_true_labels(self, batch):
        return np.asarray(batch[1])

    def get_predicted_labels(self, batch):
        return (np.asarray(batch[0]).reshape(len(batch[0]), -1).mean(axis=1) >= 0.5).astype(int)


def _numeric_dataset(n_samples: int = 40) -> MIADataset:
    x = np.linspace(0.0, 1.0, n_samples * 3).reshape(n_samples, 3)
    return MIADataset(
        Dataset.from_dict(
            {
                "x": x.tolist(),
                "y": (x.mean(axis=1) >= 0.5).astype(int).tolist(),
                "membership": ([True, False] * (n_samples // 2)),
            }
        )
    )


def _numeric_loader(dataset: MIADataset):
    yield np.asarray(dataset["x"]), np.asarray(dataset["y"])


def _forest_state(mia):
    return [tree.tree_.threshold.copy() for tree in mia.state.binary_classifier.estimators_]


def test_direct_attack_model_same_seed_reproduces_scores_and_fitted_state():
    dataset = _numeric_dataset()

    def run(seed):
        mia = DirectAttackModelMIA(_NumericWrapper(), LogitsExtractor(), seed=seed)
        mia.fit_mia(dataset, _numeric_loader)
        return mia.compute_mia_score(dataset, _numeric_loader), _forest_state(mia)

    scores_a, state_a = run(7)
    scores_b, state_b = run(7)
    scores_c, state_c = run(8)

    np.testing.assert_array_equal(scores_a, scores_b)
    assert all(np.array_equal(a, b) for a, b in zip(state_a, state_b, strict=True))
    assert not all(np.array_equal(a, c) for a, c in zip(state_a, state_c, strict=True))
    assert not np.array_equal(scores_a, scores_c)


class _ShadowPool:
    def __init__(self):
        masks = [[(model + sample) % 2 == 0 for sample in range(20)] for model in range(6)]
        self.resampling_details = ResamplingDetails(membership_masks=masks)

    def assert_same_training_dataset_size(self, dataset):
        assert len(dataset) == 20

    def get_signals(self, dataset, dataloader_builder, signal_extractor):
        base = np.asarray(dataset["x"])
        return np.stack([base + model * 0.03 for model in range(6)])


def test_shadow_attack_model_same_seed_reproduces_scores_and_fitted_state():
    dataset = _numeric_dataset(20)

    def run(seed):
        mia = ShadowAttackModelMIA(_NumericWrapper(), _ShadowPool(), LogitsExtractor(), seed=seed)  # type: ignore[arg-type]
        mia.fit_mia(dataset, _numeric_loader)
        return mia.compute_mia_score(dataset, _numeric_loader), _forest_state(mia)

    scores_a, state_a = run(17)
    scores_b, state_b = run(17)
    _, state_c = run(18)

    np.testing.assert_array_equal(scores_a, scores_b)
    assert all(np.array_equal(a, b) for a, b in zip(state_a, state_b, strict=True))
    assert not all(np.array_equal(a, c) for a, c in zip(state_a, state_c, strict=True))


def test_noise_label_only_same_seed_reproduces_scores():
    batch = (np.full((24, 4), 0.5), np.ones(24, dtype=int))

    def run(seed):
        perturbator = ScikitGaussianNoisePerturbator(std=0.4)
        mia = NoiseLabelOnlyMIA(_NumericWrapper(), perturbator, n_queries=31, seed=seed)  # type: ignore[arg-type]
        return mia.compute_batch_mia_score(batch)

    scores_a = run(3)
    scores_b = run(3)
    scores_c = run(4)

    np.testing.assert_array_equal(scores_a, scores_b)
    assert not np.array_equal(scores_a, scores_c)


class _FakeNeighborGenerator(AbstractPerturbator[dict[str, list[str]]]):
    def __init__(self, seed=None, num_neighbors=8):
        super().__init__(seed)
        self._num_neighbors = num_neighbors

    def perturbate(self, batch):
        neighbors = []
        for _ in batch["text"]:
            values = self._np_rn_generator.normal(size=self._num_neighbors)
            neighbors.append({"text": [str(value) for value in values]})
        return neighbors, np.ones(len(batch["text"]), dtype=bool)


class _TextLossWrapper:
    def get_loss(self, batch):
        return np.asarray([float(text) for text in batch["text"]])


def test_neighborhood_same_seed_reproduces_scores():
    batch = {"text": ["0", "1", "2"]}

    def run(seed):
        generator = _FakeNeighborGenerator()
        mia = NeighborhoodMIA(_TextLossWrapper(), generator, neighbors_batch_size=4, seed=seed)  # type: ignore[arg-type]
        return mia.compute_batch_mia_score(batch)

    scores_a = run(29)
    scores_b = run(29)
    scores_c = run(30)

    np.testing.assert_array_equal(scores_a, scores_b)
    assert not np.array_equal(scores_a, scores_c)


class _RMIAFakePool:
    def __init__(self):
        self.resampling_details = ResamplingDetails(
            membership_masks=[[(model + sample) % 2 == 0 for sample in range(20)] for model in range(6)]
        )

    def assert_same_training_dataset_size(self, dataset):
        assert len(dataset) == 20


def test_rmia_same_seed_reproduces_scores_and_fitted_state():
    dataset = _numeric_dataset(20)
    ratios = np.linspace(0.5, 2.5, len(dataset))

    def run(seed):
        mia = RMIA(_NumericWrapper(), _RMIAFakePool(), z_sample_fraction=0.4, seed=seed)  # type: ignore[arg-type]
        mia._warn_if_local_shadow_pool = MethodType(lambda self: None, mia)  # type: ignore[method-assign]
        mia._compute_ratios = MethodType(lambda self, *args, **kwargs: ratios.copy(), mia)  # type: ignore[method-assign]
        scores = mia.fit_compute_mia_score(dataset, _numeric_loader)
        return scores, mia.state.ratio_z

    scores_a, state_a = run(101)
    scores_b, state_b = run(101)
    scores_c, state_c = run(102)

    np.testing.assert_array_equal(scores_a, scores_b)
    np.testing.assert_array_equal(state_a, state_b)
    assert not np.array_equal(state_a, state_c)
    assert not np.array_equal(scores_a, scores_c)


def test_hsja_uses_a_reproducible_local_seed_stream(monkeypatch):
    recorded_seeds = []

    def fake_gradient(*, x_orig, x_boundary, seed, **kwargs):
        recorded_seeds.append(seed)
        direction = np.ones_like(x_orig)
        return direction, direction, direction

    monkeypatch.setattr(
        "paname.perturbators.hsja_perturbation.get_gradient_estimate_wrt_input",
        fake_gradient,
    )

    def run(seed):
        recorded_seeds.clear()
        perturbator = HopSkipJumpPerturbator(
            _NumericWrapper(), n_iter=2, initial_num_evals=2, n_binary_search_steps=2, seed=seed
        )
        result, _ = perturbator.perturbate(
            (np.zeros((1, 1, 2, 2)), None),
            x_seed=np.ones((1, 1, 2, 2)),
            target_label=1,
        )
        return result[0], recorded_seeds.copy()

    result_a, seeds_a = run(53)
    result_b, seeds_b = run(53)
    _, seeds_c = run(54)
    np.testing.assert_array_equal(result_a, result_b)
    assert seeds_a == seeds_b
    assert seeds_a != seeds_c


def test_multitarget_hsja_same_seed_reproduces_scores_and_fitted_state(monkeypatch):
    class _SeededHSJAStub:
        def __init__(self, *args, seed=None, **kwargs):
            assert seed is not None
            self.factor = 1.0 + seed / 1000

        def perturbate(self, batch, x_seed, **kwargs):
            x_adv = x_seed * self.factor
            return (x_adv, None), np.ones(len(x_adv), dtype=bool)

    monkeypatch.setattr("paname.extraction_techniques.mia.hop_skip_jump.HopSkipJumpPerturbator", _SeededHSJAStub)
    auxiliary = MIADataset(
        Dataset.from_dict(
            {
                "x": [np.zeros((1, 2, 2)).tolist(), np.ones((1, 2, 2)).tolist()],
                "y": [0, 1],
                "membership": [False, False],
            }
        )
    )

    def loader(dataset):
        yield np.asarray(dataset["x"]), np.asarray(dataset["y"])

    def run(seed):
        mia = MultiTargetHSJA(_NumericWrapper(), n_classes=2, n_iter=2, seed=seed)
        mia.fit_mia(auxiliary, loader)
        score = mia.compute_batch_mia_score((np.full((1, 1, 2, 2), 0.25), np.array([0])))
        return score, mia.D_aux

    scores_a, state_a = run(11)
    scores_b, state_b = run(11)
    scores_c, _ = run(12)
    np.testing.assert_array_equal(scores_a, scores_b)
    assert all(np.array_equal(a, b) for a, b in zip(state_a, state_b, strict=True))
    assert not np.array_equal(scores_a, scores_c)


@pytest.mark.parametrize("global_seed", [1, 999])
def test_seeded_mia_does_not_depend_on_numpy_global_rng(global_seed):
    np.random.seed(global_seed)
    batch = (np.full((12, 2), 0.5), np.ones(12, dtype=int))
    mia_a = NoiseLabelOnlyMIA(
        _NumericWrapper(), ScikitGaussianNoisePerturbator(std=0.4), n_queries=13, seed=73  # type: ignore[arg-type]
    )
    scores_a = mia_a.compute_batch_mia_score(batch)

    np.random.random(1000)
    mia_b = NoiseLabelOnlyMIA(
        _NumericWrapper(), ScikitGaussianNoisePerturbator(std=0.4), n_queries=13, seed=73  # type: ignore[arg-type]
    )
    scores_b = mia_b.compute_batch_mia_score(batch)
    np.testing.assert_array_equal(scores_a, scores_b)
