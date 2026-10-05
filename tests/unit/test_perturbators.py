# SPDX-FileCopyrightText: 2026 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense
import random

import numpy as np
import pytest
import torch

from paname.perturbators.base import AbstractPerturbator, PerturbationResult
from paname.perturbators.gaussian import ScikitGaussianNoisePerturbator, TorchGaussianNoisePerturbator
from paname.perturbators.text_neighbors import TextNeighborPerturbator


class TestBasePerturbator:
    def test_make_base_python_rn_generator(self):
        generator = AbstractPerturbator._make_base_python_rn_generator(seed=1999)
        assert isinstance(generator, random.Random)
        generator = AbstractPerturbator._make_base_python_rn_generator()
        assert isinstance(generator, random.Random)

    def test_make_numpy_rn_generator(self):
        """Test the creation of a NumPy random generator."""
        generator = AbstractPerturbator._make_numpy_rn_generator(1999)
        assert isinstance(generator, np.random.Generator)
        generator = AbstractPerturbator._make_numpy_rn_generator()
        assert isinstance(generator, np.random.Generator)

    def test_make_torch_rn_generator(self):
        """Test the creation of a PyTorch random generator."""
        generator = AbstractPerturbator._make_torch_rn_generator(1999, "cpu")
        assert isinstance(generator, torch.Generator)

    def test_get_or_add_device_torch_rn_generator(self):
        """Test the retrieval or creation of a PyTorch generator for a specific device."""

        class ConcreteAbstractPerturbator(AbstractPerturbator[list[str]]):  # dummy implem
            def perturbate(self, data: list[str]) -> PerturbationResult[list[str]]:
                return PerturbationResult([data], None)

        dummy_pertubator = ConcreteAbstractPerturbator(1999)
        generator = dummy_pertubator._get_or_add_device_torch_rn_generator("cpu")
        assert isinstance(generator, torch.Generator)
        assert isinstance(dummy_pertubator._torch_device_rn_generators, dict)
        assert list(dummy_pertubator._torch_device_rn_generators.keys()) == ["cpu"]

        generator2 = dummy_pertubator._get_or_add_device_torch_rn_generator("cpu")
        assert generator == generator2  # if ussing th right already created generator
        assert list(dummy_pertubator._torch_device_rn_generators.keys()) == ["cpu"]  # check if still one entry

    def test_torch_rn_generator_deterministic(self):
        generator1 = AbstractPerturbator._make_torch_rn_generator(1999, "cpu")
        generator2 = AbstractPerturbator._make_torch_rn_generator(1999, "cpu")
        generator3 = AbstractPerturbator._make_torch_rn_generator(2000, "cpu")

        random_numbers1 = torch.randint(0, 100, (5,), generator=generator1)
        random_numbers2 = torch.randint(0, 100, (5,), generator=generator2)
        random_numbers3 = torch.randint(0, 100, (5,), generator=generator3)

        assert torch.equal(random_numbers1, random_numbers2)
        assert not torch.equal(random_numbers1, random_numbers3)


class TestScikitGaussianNoisePerturbator:
    @pytest.fixture
    def perturbator(self):
        return ScikitGaussianNoisePerturbator(std=0.1, seed=42)

    def test_perturb_shape_preservation(self, perturbator):
        x = np.random.rand(10, 5)
        y = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
        data = (x, y)

        variations, masks = perturbator.perturbate(data, 1)
        perturbed_x, perturbed_y = variations[0]

        assert len(variations) == 1
        assert masks is None
        assert perturbed_x.shape == x.shape
        assert np.array_equal(perturbed_y, y)

    def test_perturb_dtype_preservation(self, perturbator):
        x = np.random.rand(10, 5).astype(np.float32)
        y = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
        data = (x, y)

        variations, _ = perturbator.perturbate(data)
        perturbed_x, _ = variations[0]

        assert perturbed_x.dtype == x.dtype

    def test_zero_std_returns_identical_features(self):
        perturbator = ScikitGaussianNoisePerturbator(std=0.0, seed=42)

        x = np.random.rand(20, 5)
        y = np.arange(20)

        variations, _ = perturbator.perturbate((x, y))
        perturbed_x, _ = variations[0]

        assert np.array_equal(perturbed_x, x)

    def test_perturb_reproducibility(self):
        perturbator1 = ScikitGaussianNoisePerturbator(std=0.1, seed=42)
        perturbator2 = ScikitGaussianNoisePerturbator(std=0.1, seed=42)

        x = np.random.rand(10, 5)
        y = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
        batch = (x, y)

        variations1, _ = perturbator1.perturbate(batch)
        variations2, _ = perturbator2.perturbate(batch)

        assert np.allclose(variations1[0][0], variations2[0][0])

    def test_perturb_different_seeds(self):
        perturbator1 = ScikitGaussianNoisePerturbator(std=0.1, seed=42)
        perturbator2 = ScikitGaussianNoisePerturbator(std=0.1, seed=123)

        x = np.zeros((10, 5))
        y = np.arange(10)
        data = (x, y)

        variations1, _ = perturbator1.perturbate(data)
        variations2, _ = perturbator2.perturbate(data)

        assert not np.allclose(variations1[0][0], variations2[0][0])

    def test_perturb_successive_calls_different(self, perturbator):
        x = np.zeros((10, 5))
        y = np.arange(10)
        data = (x, y)

        variations1, _ = perturbator.perturbate(data)
        variations2, _ = perturbator.perturbate(data)

        assert not np.allclose(variations1[0][0], variations2[0][0])

    def test_perturb_noise_magnitude(self, perturbator):
        x = np.zeros((1000, 5))
        y = np.array([0] * 1000)
        data = (x, y)

        variations, _ = perturbator.perturbate(data)
        perturbed_x, _ = variations[0]

        # Check that the empirical std is close to the specified std
        empirical_std = np.std(perturbed_x)
        assert np.isclose(empirical_std, perturbator.std, atol=0.05)

    def test_perturb_empty_batch(self, perturbator):
        x = np.array([]).reshape(0, 5)
        y = np.array([])
        data = (x, y)

        variations, _ = perturbator.perturbate(data)
        perturbed_x, perturbed_y = variations[0]

        assert perturbed_x.shape == x.shape
        assert np.array_equal(perturbed_y, y)

    def test_perturb_multiples_perturbs(self):
        perturbator = ScikitGaussianNoisePerturbator(std=0.1, seed=42)

        x = np.random.rand(10, 5)
        y = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
        data = (x, y)

        variations, _ = perturbator.perturbate(data, n_perturb=2)

        assert not np.allclose(variations[0][0], variations[1][0])


class TestTorchGaussianNoisePerturbator:
    @pytest.fixture
    def perturbator(self):
        return TorchGaussianNoisePerturbator(std=0.1, seed=42)

    def test_perturb_shape_preservation(self, perturbator):
        x = torch.rand(10, 5)
        y = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
        data = (x, y)

        perturbed_data, _ = perturbator.perturbate(data)
        perturbed_x, y_copy = perturbed_data[0]

        assert perturbed_x.shape == x.shape
        assert torch.equal(y, y_copy)

    def test_perturb_dtype_preservation(self, perturbator):
        x = torch.rand(10, 5, dtype=torch.float32)
        y = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
        data = (x, y)

        perturbed_data, _ = perturbator.perturbate(data)
        perturbed_x, _ = perturbed_data[0]

        assert perturbed_x.dtype == x.dtype

    def test_perturb_reproducibility(self):
        perturbator1 = TorchGaussianNoisePerturbator(std=0.1, seed=42)
        perturbator2 = TorchGaussianNoisePerturbator(std=0.1, seed=42)

        x = torch.rand(10, 5)
        y = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
        data = (x, y)

        perturbed_data1, _ = perturbator1.perturbate(data)
        perturbed_data2, _ = perturbator2.perturbate(data)

        assert torch.allclose(perturbed_data1[0][0], perturbed_data2[0][0])

    def test_perturb_different_seeds(self):
        perturbator1 = TorchGaussianNoisePerturbator(std=0.1, seed=42)
        perturbator2 = TorchGaussianNoisePerturbator(std=0.1, seed=123)

        x = torch.zeros(10, 5)
        y = torch.arange(10)
        data = (x, y)

        perturbed_x1, _ = perturbator1.perturbate(data)
        perturbed_x2, _ = perturbator2.perturbate(data)

        assert not torch.allclose(perturbed_x1[0][0], perturbed_x2[0][0])

    def test_perturb_successive_calls_different(self, perturbator):
        x = torch.zeros(10, 5)
        y = torch.arange(10)
        batch = (x, y)

        perturbed_x1, _ = perturbator.perturbate(batch)
        perturbed_x2, _ = perturbator.perturbate(batch)

        assert not torch.allclose(perturbed_x1[0][0], perturbed_x2[0][0])

    def test_perturb_noise_magnitude(self, perturbator):
        x = torch.zeros(1000, 5)
        y = torch.tensor([0] * 1000)
        batch = (x, y)

        perturbed_data, _ = perturbator.perturbate(batch)
        perturbed_x, _ = perturbed_data[0]

        # Check that the empirical std is close to the specified std
        empirical_std = torch.std(perturbed_x)
        assert torch.isclose(empirical_std, torch.tensor(perturbator.std), atol=0.05)

    def test_perturb_device_consistency(self, perturbator):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        x = torch.rand(10, 5, device=device)
        y = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7, 8, 9], device=device)
        batch = (x, y)

        perturbed_data, _ = perturbator.perturbate(batch)
        perturbed_x, perturbed_y = perturbed_data[0]

        assert perturbed_x.device == x.device
        assert perturbed_y.device == y.device

    def test_perturb_empty_batch(self, perturbator):
        x = torch.empty(0, 5)
        y = torch.empty(0, dtype=torch.long)
        batch = (x, y)

        perturbed_data, _ = perturbator.perturbate(batch)
        perturbed_x, perturbed_y = perturbed_data[0]

        assert perturbed_x.shape == x.shape
        assert torch.equal(perturbed_y, y)

    def test_perturb_multiples_perturbs(self):
        perturbator = TorchGaussianNoisePerturbator(std=0.1, seed=42)

        x = torch.zeros(10, 5)
        y = torch.arange(10)
        data = (x, y)

        perturbed, _ = perturbator.perturbate(data, n_perturb=2)

        assert not torch.allclose(perturbed[0][0], perturbed[1][0])


class TestTextNeighborPerturbator:
    @pytest.fixture
    def perturbator(self):
        return TextNeighborPerturbator(seed=42, num_neighbors=5, top_k=100, token_dropout_p=0.3, device="cpu")

    def test_perturb_text(self, perturbator):
        example = [
            "This library aims to facilitate the assessment of AI model compliance with the law ",
            "This library aggregates and standardizes the implementation of data extraction techniques",
            "This libary aims to evaluate to what extent a ml model memorizes personal data.",
        ]
        batch = {"text": example}
        perturbed_batch, _ = perturbator.perturbate(batch)

        assert isinstance(perturbed_batch, list)
        assert len(perturbed_batch) == 3
        assert len(perturbed_batch[0]["text"]) == 5

        # check if random generator still at the same state after running with a len(5) int list
        assert torch.empty(5, dtype=torch.int).to(perturbator._device).random_(
            0, 11, generator=perturbator._get_or_add_device_torch_rn_generator(perturbator._device)
        ).tolist() == [5, 7, 0, 0, 8]

        # TOADD test on text which is still not deterministic
