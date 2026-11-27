# SPDX-FileCopyrightText: 2026 PANAME Consortium (ANSSI, CNIL, Inria and PEReN)
#
# SPDX-License-Identifier: MIT

# pylint: disable=protected-access,arguments-differ,unused-argument,unused-variable

import random
from unittest import mock

import numpy as np
import pytest
import torch

from paname.perturbators.base import AbstractPerturbator, PerturbationResult
from paname.perturbators.gaussian import SklearnGaussianNoisePerturbator, TorchGaussianNoisePerturbator
from paname.perturbators.hsja import HopSkipJumpPerturbator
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
                return PerturbationResult(tuple([data]))

        dummy_perturbator = ConcreteAbstractPerturbator(1999)
        generator = dummy_perturbator._get_or_add_device_torch_rn_generator("cpu")
        assert isinstance(generator, torch.Generator)
        assert isinstance(dummy_perturbator._torch_device_rn_generators, dict)
        assert list(dummy_perturbator._torch_device_rn_generators.keys()) == ["cpu"]

        generator2 = dummy_perturbator._get_or_add_device_torch_rn_generator("cpu")
        assert generator == generator2  # if ussing th right already created generator
        assert list(dummy_perturbator._torch_device_rn_generators.keys()) == ["cpu"]  # check if still one entry

    def test_torch_rn_generator_deterministic(self):
        generator1 = AbstractPerturbator._make_torch_rn_generator(1999, "cpu")
        generator2 = AbstractPerturbator._make_torch_rn_generator(1999, "cpu")
        generator3 = AbstractPerturbator._make_torch_rn_generator(2000, "cpu")

        random_numbers1 = torch.randint(0, 100, (5,), generator=generator1)
        random_numbers2 = torch.randint(0, 100, (5,), generator=generator2)
        random_numbers3 = torch.randint(0, 100, (5,), generator=generator3)

        assert torch.equal(random_numbers1, random_numbers2)
        assert not torch.equal(random_numbers1, random_numbers3)


class TestSklearnGaussianNoisePerturbator:
    @pytest.fixture
    def perturbator(self):
        return SklearnGaussianNoisePerturbator(std=0.1, seed=42)

    def test_perturb_shape_preservation(self, perturbator):
        x = np.random.rand(10, 5)
        y = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
        data = (x, y)

        result = perturbator.perturbate(data, 1)
        perturbations = result.perturbations
        perturbed_x, perturbed_y = perturbations[0]

        assert len(perturbations) == 1
        assert perturbed_x.shape == x.shape
        assert np.array_equal(perturbed_y, y)

    def test_perturb_dtype_preservation(self, perturbator):
        x = np.random.rand(10, 5).astype(np.float32)
        y = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
        data = (x, y)

        result = perturbator.perturbate(data)
        perturbations = result.perturbations
        perturbed_x, _ = perturbations[0]

        assert perturbed_x.dtype == x.dtype

    def test_zero_std_returns_identical_features(self):
        perturbator = SklearnGaussianNoisePerturbator(std=0.0, seed=42)

        x = np.random.rand(20, 5)
        y = np.arange(20)

        result = perturbator.perturbate((x, y))
        perturbations = result.perturbations
        perturbed_x, _ = perturbations[0]

        assert np.array_equal(perturbed_x, x)

    def test_perturb_reproducibility(self):
        perturbator1 = SklearnGaussianNoisePerturbator(std=0.1, seed=42)
        perturbator2 = SklearnGaussianNoisePerturbator(std=0.1, seed=42)

        x = np.random.rand(10, 5)
        y = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
        batch = (x, y)

        result1 = perturbator1.perturbate(batch)
        result2 = perturbator2.perturbate(batch)

        assert np.allclose(result1.perturbations[0][0], result2.perturbations[0][0])

    def test_perturb_different_seeds(self):
        perturbator1 = SklearnGaussianNoisePerturbator(std=0.1, seed=42)
        perturbator2 = SklearnGaussianNoisePerturbator(std=0.1, seed=123)

        x = np.zeros((10, 5))
        y = np.arange(10)
        data = (x, y)

        result1 = perturbator1.perturbate(data)
        result2 = perturbator2.perturbate(data)

        assert not np.allclose(result1.perturbations[0][0], result2.perturbations[0][0])

    def test_perturb_successive_calls_different(self, perturbator):
        x = np.zeros((10, 5))
        y = np.arange(10)
        data = (x, y)

        result1 = perturbator.perturbate(data)
        result2 = perturbator.perturbate(data)

        assert not np.allclose(result1.perturbations[0][0], result2.perturbations[0][0])

    def test_perturb_noise_magnitude(self, perturbator):
        x = np.zeros((1000, 5))
        y = np.array([0] * 1000)
        data = (x, y)

        result = perturbator.perturbate(data)
        perturbations = result.perturbations
        perturbed_x, _ = perturbations[0]

        # Check that the empirical std is close to the specified std
        empirical_std = np.std(perturbed_x)
        assert np.isclose(empirical_std, perturbator.std, atol=0.05)

    def test_perturb_empty_batch(self, perturbator):
        x = np.array([]).reshape(0, 5)
        y = np.array([])
        data = (x, y)

        result = perturbator.perturbate(data)
        perturbations = result.perturbations
        perturbed_x, perturbed_y = perturbations[0]

        assert perturbed_x.shape == x.shape
        assert np.array_equal(perturbed_y, y)

    def test_perturb_multiples_perturbs(self):
        perturbator = SklearnGaussianNoisePerturbator(std=0.1, seed=42)

        x = np.random.rand(10, 5)
        y = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
        data = (x, y)

        result = perturbator.perturbate(data, num_perturb=2)
        perturbations = result.perturbations

        assert not np.allclose(perturbations[0][0], perturbations[1][0])


class TestTorchGaussianNoisePerturbator:
    @pytest.fixture
    def perturbator(self):
        return TorchGaussianNoisePerturbator(std=0.1, seed=42)

    def test_perturb_shape_preservation(self, perturbator):
        x = torch.rand(10, 5)
        y = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
        data = (x, y)

        result = perturbator.perturbate(data)
        perturbed_data = result.perturbations
        perturbed_x, y_copy = perturbed_data[0]

        assert perturbed_x.shape == x.shape
        assert torch.equal(y, y_copy)

    def test_perturb_dtype_preservation(self, perturbator):
        x = torch.rand(10, 5, dtype=torch.float32)
        y = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
        data = (x, y)

        result = perturbator.perturbate(data)
        perturbed_data = result.perturbations
        perturbed_x, _ = perturbed_data[0]

        assert perturbed_x.dtype == x.dtype

    def test_perturb_reproducibility(self):
        perturbator1 = TorchGaussianNoisePerturbator(std=0.1, seed=42)
        perturbator2 = TorchGaussianNoisePerturbator(std=0.1, seed=42)

        x = torch.rand(10, 5)
        y = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
        data = (x, y)

        result1 = perturbator1.perturbate(data)
        result2 = perturbator2.perturbate(data)

        assert torch.allclose(result1.perturbations[0][0], result2.perturbations[0][0])

    def test_perturb_different_seeds(self):
        perturbator1 = TorchGaussianNoisePerturbator(std=0.1, seed=42)
        perturbator2 = TorchGaussianNoisePerturbator(std=0.1, seed=123)

        x = torch.zeros(10, 5)
        y = torch.arange(10)
        data = (x, y)

        result1 = perturbator1.perturbate(data)
        result2 = perturbator2.perturbate(data)

        assert not torch.allclose(result1.perturbations[0][0], result2.perturbations[0][0])

    def test_perturb_successive_calls_different(self, perturbator):
        x = torch.zeros(10, 5)
        y = torch.arange(10)
        batch = (x, y)

        result1 = perturbator.perturbate(batch)
        result2 = perturbator.perturbate(batch)

        assert not torch.allclose(result1.perturbations[0][0], result2.perturbations[0][0])

    def test_perturb_noise_magnitude(self, perturbator):
        x = torch.zeros(1000, 5)
        y = torch.tensor([0] * 1000)
        batch = (x, y)

        result = perturbator.perturbate(batch)
        perturbed_data = result.perturbations
        perturbed_x, _ = perturbed_data[0]

        # Check that the empirical std is close to the specified std
        empirical_std = torch.std(perturbed_x)
        assert torch.isclose(empirical_std, torch.tensor(perturbator.std), atol=0.05)

    def test_perturb_device_consistency(self, perturbator):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        x = torch.rand(10, 5, device=device)
        y = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7, 8, 9], device=device)
        batch = (x, y)

        result = perturbator.perturbate(batch)
        perturbed_data = result.perturbations
        perturbed_x, perturbed_y = perturbed_data[0]

        assert perturbed_x.device == x.device
        assert perturbed_y.device == y.device

    def test_perturb_empty_batch(self, perturbator):
        x = torch.empty(0, 5)
        y = torch.empty(0, dtype=torch.long)
        batch = (x, y)

        result = perturbator.perturbate(batch)
        perturbed_data = result.perturbations
        perturbed_x, perturbed_y = perturbed_data[0]

        assert perturbed_x.shape == x.shape
        assert torch.equal(perturbed_y, y)

    def test_perturb_multiples_perturbs(self):
        perturbator = TorchGaussianNoisePerturbator(std=0.1, seed=42)

        x = torch.zeros(10, 5)
        y = torch.arange(10)
        data = (x, y)

        result = perturbator.perturbate(data, num_perturb=2)
        perturbed = result.perturbations

        assert not torch.allclose(perturbed[0][0], perturbed[1][0])


class TestTextNeighborPerturbator:
    @staticmethod
    def _make_mock_neighbor_perturbator(
        seed: int = 42,
        token_dropout_p: float = 0.3,
        max_tokens_to_mask: int | None = None,
        top_k: int = 10,
        neighbors_batch_size: int = 25,
    ):
        """Build a TextNeighborPerturbator whose underlying MLM is fully mocked.

        No transformers model is instantiated and nothing is downloaded: the
        tokenizer/model factories and the HuggingfaceMaskedLMWrapper are replaced by
        mocks exposing only the attributes and calls the perturbator relies on.
        """
        wrapper = mock.MagicMock()
        tokenizer = wrapper.tokenizer
        tokenizer.model_max_length = 20
        tokenizer.return_value.input_ids = torch.tensor([[0, 1, 2, 3, 4, 5]])
        model = wrapper.model
        model.device = torch.device("cpu")
        model.dtype = torch.float32
        # The perturbator reads the search model's .device for its torch RNG generators,
        # so the fake search model must expose a real torch.device.
        search_model = mock.MagicMock()
        search_model.device = torch.device("cpu")

        with (
            mock.patch("paname.perturbators.text_neighbors.AutoTokenizer.from_pretrained"),
            mock.patch(
                "paname.perturbators.text_neighbors.AutoModelForMaskedLM.from_pretrained", return_value=search_model
            ),
            mock.patch("paname.perturbators.text_neighbors.HuggingfaceMaskedLMWrapper", return_value=wrapper),
        ):
            perturbator = TextNeighborPerturbator(
                seed=seed,
                token_dropout_p=token_dropout_p,
                max_tokens_to_mask=max_tokens_to_mask,
                top_k=top_k,
                neighbors_batch_size=neighbors_batch_size,
                device="cpu",
            )

        return perturbator, wrapper

    @pytest.mark.parametrize(
        ("token_dropout_p", "should_raise"),
        [
            (1.0, True),  # >= 1.0 is invalid
            (-0.1, True),  # negative is invalid
            (1.5, True),  # > 1 is invalid
            (0.0, False),  # boundary of valid [0, 1) range
            (0.5, False),  # midpoint of valid range
        ],
    )
    def test_init_token_dropout_validation(self, token_dropout_p, should_raise):
        if should_raise:
            with pytest.raises(ValueError, match="token_dropout"):
                self._make_mock_neighbor_perturbator(token_dropout_p=token_dropout_p)
        else:
            perturbator, _ = self._make_mock_neighbor_perturbator(token_dropout_p=token_dropout_p)
            assert perturbator.token_dropout_p == token_dropout_p

    def test_prepare_embedding_shapes_and_dtype(self):
        perturbator, _ = self._make_mock_neighbor_perturbator()
        embedding = np.arange(2 * 6 * 3, dtype=np.float32).reshape(2, 6, 3)
        out = perturbator._prepare_embedding(embedding)
        assert isinstance(out, torch.Tensor)
        assert out.shape == (1, 2, 6, 3)
        assert out.dtype == torch.float32
        assert torch.equal(out[0], torch.as_tensor(embedding))

    @pytest.mark.parametrize("max_tokens_to_mask", [None, 10])
    def test_select_positions_all_when_unbounded_or_max_ge_length(self, max_tokens_to_mask):
        # None -> every position; or max >= length -> every position, always
        # skipping the special token at 0.
        perturbator, _ = self._make_mock_neighbor_perturbator(max_tokens_to_mask=max_tokens_to_mask)
        tokenized = torch.tensor([[0, 10, 11, 12, 13]])
        assert perturbator._select_positions(tokenized) == [1, 2, 3, 4]

    def test_select_positions_subsample_deterministic(self):
        perturbator, _ = self._make_mock_neighbor_perturbator(max_tokens_to_mask=2, seed=99)
        tokenized = torch.tensor([[0, 10, 11, 12, 13]])

        # same seed -> same single subset (each call is the first random draw)
        perturbator2, _ = self._make_mock_neighbor_perturbator(max_tokens_to_mask=2, seed=99)
        subset = perturbator._select_positions(tokenized)
        subset2 = perturbator2._select_positions(tokenized)

        assert isinstance(subset, list)
        assert len(subset) == 2
        # positions must belong to the allowed range (exclude special token at 0)
        assert all(1 <= p <= 4 for p in subset)
        assert subset == subset2

    def test_select_positions_differs_across_seeds_when_subsampling(self):
        p1, _ = self._make_mock_neighbor_perturbator(max_tokens_to_mask=2, seed=67)
        p2, _ = self._make_mock_neighbor_perturbator(max_tokens_to_mask=2, seed=68)
        tokenized = torch.tensor([[0, 10, 11, 12, 13, 14, 15, 16, 17]])
        assert p1._select_positions(tokenized) != p2._select_positions(tokenized)

    def test_apply_token_dropout_zero_p_is_identity(self):
        # With token_dropout_p == 0 the scaling factor is 1/(1-0) == 1 and the
        # mask is all-ones, so the embeddings are left unchanged.
        perturbator, _ = self._make_mock_neighbor_perturbator(token_dropout_p=0.0)
        embeddings = torch.arange(2 * 5 * 3, dtype=torch.float32).reshape(2, 5, 3)
        original = embeddings.clone()
        positions = [1, 2]

        out = perturbator._apply_token_dropout(embeddings, positions)

        assert torch.equal(out, original)

    def test_apply_token_dropout_only_touches_selected_positions(self):
        # Only the token rows listed in ``positions`` may be rescaled; every
        # other position keeps its exact value regardless of the mask.
        perturbator, _ = self._make_mock_neighbor_perturbator(token_dropout_p=0.5, seed=99)
        embeddings = torch.arange(3 * 6 * 2, dtype=torch.float32).reshape(3, 6, 2)
        positions = [1, 2]
        untouched_positions = [0, 3, 4, 5]

        out = perturbator._apply_token_dropout(embeddings, positions)

        for pos in untouched_positions:
            assert torch.equal(out[:, pos], embeddings[:, pos])

    @pytest.mark.parametrize(
        ("top_k", "logits", "positions"),
        [
            # struct/topk scenario: position 1 has target=1, position 3 target=3,
            # each exercising the exclusion branch.
            (
                3,
                torch.tensor(
                    [
                        [
                            [0.0, 5.0, 1.0, 2.0, 3.0],
                            [0.0, 1.0, 1.0, 1.0, 1.0],
                            [0.0, 1.0, 1.0, 1.0, 1.0],
                            [0.0, 1.0, 1.0, 1.0, 1.0],
                            [0.0, 1.0, 1.0, 1.0, 1.0],
                        ],
                        [
                            [0.0, 1.0, 2.0, 4.0, 3.0],
                            [0.0, 1.0, 1.0, 1.0, 1.0],
                            [0.0, 1.0, 1.0, 1.0, 1.0],
                            [0.0, 1.0, 1.0, 1.0, 1.0],
                            [0.0, 1.0, 1.0, 1.0, 1.0],
                        ],
                    ],
                    dtype=torch.float32,
                ),
                [1, 3],
            ),
            # near-maximal original-prob scenario: target token (id=1) dominates
            # the softmax so the denominator 1 - p + EPSILON is tiny but positive;
            # id=2 is the strongest non-target alternative.
            (
                2,
                torch.tensor(
                    [
                        [
                            [0.0, 20.0, 1.0, 0.0, 0.0],
                            [0.0, 1.0, 1.0, 1.0, 1.0],
                            [0.0, 1.0, 1.0, 1.0, 1.0],
                            [0.0, 1.0, 1.0, 1.0, 1.0],
                            [0.0, 1.0, 1.0, 1.0, 1.0],
                        ],
                    ],
                    dtype=torch.float32,
                ),
                [1],
            ),
        ],
    )
    def test_score_candidate_batch_struct_and_topk(self, top_k, logits, positions):
        perturbator, wrapper = self._make_mock_neighbor_perturbator(top_k=top_k)
        wrapper.model.return_value.logits = logits
        tokenized = torch.tensor([[0, 1, 2, 3, 4]])
        embedding = torch.ones(1, 5, 3, dtype=torch.float32)

        out = perturbator._score_candidate_batch(tokenized, embedding, positions)

        assert isinstance(out, list)
        assert all(len(item) == 3 and isinstance(item[0], (int, float, np.floating)) for item in out)
        # a candidate must never equal the target token of the position it replaces
        assert all(candidate != tokenized[0, position].item() for _, position, candidate in out)
        # at most top_k candidates per sampled position
        assert len(out) <= len(positions) * perturbator.top_k
        # for the dominating-logit scenario at least one alternative is returned
        if top_k == 2:
            assert out, "expected at least one non-target candidate"
        # every returned score is finite and non-negative
        assert all(np.isfinite(score) for score, _, _ in out)
        assert all(score >= 0 for score, _, _ in out)

    def test_score_candidates_batches_and_limits(self):
        perturbator, wrapper = self._make_mock_neighbor_perturbator(top_k=2, neighbors_batch_size=2)
        # vocab of 8 > max token id (5) so the target-token lookup stays in bounds
        wrapper.model.return_value.logits = torch.ones(2, 6, 8, dtype=torch.float32)
        tokenized = torch.tensor([[0, 1, 2, 3, 4, 5]])
        embedding = torch.ones(1, 6, 3, dtype=torch.float32)
        positions = [1, 2, 3, 4, 5]

        out = perturbator._score_candidates(tokenized, embedding, positions, num_perturb=3)

        # result trimmed to num_perturb and bounded by positions * top_k
        assert len(out) <= 3
        assert len(out) <= len(positions) * perturbator.top_k
        # the model was called once per neighbour-batch chunk (ceil(5 / 2) = 3)
        assert wrapper.model.call_count == 3

    def test_build_neighbor_texts_substitutes_positions(self):
        perturbator, wrapper = self._make_mock_neighbor_perturbator()
        tokenized = torch.tensor([[0, 1, 2, 3, 4]])
        decode_input = {}

        def fake_batch_decode(tensors, **kwargs):
            decode_input["tensors"] = tensors.clone()
            return [f"alt-{row}" for row in range(len(tensors))]

        wrapper.tokenizer.batch_decode.side_effect = fake_batch_decode

        candidate_scores = [(0.9, 1, 99), (0.8, 3, 88)]
        result = perturbator._build_neighbor_texts(tokenized, candidate_scores)

        assert result == ["alt-0", "alt-1"]
        tensors = decode_input["tensors"]
        assert tensors.shape == (2, 5)
        # substitutions were applied at the right positions
        assert tensors[0, 1] == 99
        assert tensors[1, 3] == 88

    def test_build_neighbor_texts_empty(self):
        perturbator, wrapper = self._make_mock_neighbor_perturbator()
        assert perturbator._build_neighbor_texts(torch.tensor([[0, 1, 2]]), []) == []
        wrapper.tokenizer.batch_decode.assert_not_called()

    def test_perturb_single_text_orchestrates_pipeline(self, monkeypatch):
        # Keep _perturb_single_text itself real but stub its internal steps so
        # we can assert the wiring tokenize -> prepare -> select -> score -> build.
        perturbator, wrapper = self._make_mock_neighbor_perturbator()
        calls = []

        tokenized = torch.tensor([[0, 1, 2, 3]])
        embedding = np.arange(6, dtype=np.float32).reshape(1, 2, 3)
        tensor_embed = torch.ones(1, 2, 3)

        monkeypatch.setattr(perturbator, "_tokenize", lambda text: calls.append(("tokenize", text)) or tokenized)
        monkeypatch.setattr(
            perturbator,
            "_prepare_embedding",
            lambda emb: calls.append(("prepare", emb)) or tensor_embed,
        )
        monkeypatch.setattr(perturbator, "_select_positions", lambda t: calls.append(("select", t)) or [1, 2])
        monkeypatch.setattr(
            perturbator,
            "_score_candidates",
            lambda t, e, p, n: calls.append(("score", t, e, p, n)) or [(0.9, 1, 99)],
        )
        monkeypatch.setattr(
            perturbator,
            "_build_neighbor_texts",
            lambda t, s: calls.append(("build", t, s)) or [f"neighbor-{s[0][2]}"],
        )

        result = perturbator._perturb_single_text("some text", embedding, num_perturb=3)

        assert result == ["neighbor-99"]
        assert calls[0] == ("tokenize", "some text")
        assert calls[1] == ("prepare", embedding)
        assert calls[2] == ("select", tokenized)
        assert calls[3] == ("score", tokenized, tensor_embed, [1, 2], 3)
        assert calls[4] == ("build", tokenized, [(0.9, 1, 99)])
        # the original embedding is what feeds _prepare_embedding
        assert calls[1][1] is embedding

    def test_perturb_single_text_real_pipeline_substitutes_tokens(self, monkeypatch):
        # Full internal pipeline with a real _perturb_single_text: assert real
        # neighbor texts are returned and differ from the input.
        perturbator, wrapper = self._make_mock_neighbor_perturbator(max_tokens_to_mask=1, top_k=1)
        tokenized = torch.tensor([[0, 1, 2, 3]])
        wrapper.tokenizer.return_value.input_ids = tokenized

        monkeypatch.setattr(perturbator, "_tokenize", lambda text: tokenized)
        monkeypatch.setattr(perturbator, "_prepare_embedding", lambda emb: torch.ones(1, 4, 3))
        # force an all-ones embedding so every modified position produces logits
        wrapper.model.return_value.logits = torch.ones(1, 4, 5)
        # decode returns a string reflecting the substituted candidate tokens
        wrapper.tokenizer.batch_decode.side_effect = lambda tensors, **kw: [
            f"alt-{int(tensors[r, 1])}" if tensors[r, 1] != tokenized[0, 1].item() else "no-subs"
            for r in range(len(tensors))
        ]

        neighbors = perturbator._perturb_single_text("some text", np.zeros((1, 4, 3), dtype=np.float32), num_perturb=2)

        assert isinstance(neighbors, list)
        # with top_k=1 over a single selected position, exactly one candidate
        assert len(neighbors) == 1
        # the candidate token was substituted so the decoded text reflects it
        assert neighbors[0].startswith("alt-")

    def test_perturbate_returns_perturbationresult_and_format(self, monkeypatch):
        perturbator, wrapper = self._make_mock_neighbor_perturbator()
        data = {"text": ["sentence one", "sentence two"]}
        wrapper.get_embeddings.return_value = np.zeros((2, 5, 4), dtype=np.float32)

        # deterministic: 2 real neighbors per sample
        monkeypatch.setattr(
            perturbator,
            "_perturb_single_text",
            lambda text, embedding, n: [f"{text}-n1", f"{text}-n2"],
        )

        result = perturbator.perturbate(data, num_perturb=2)

        assert isinstance(result, PerturbationResult)
        assert isinstance(result.perturbations, tuple)
        assert len(result.perturbations) == 2
        assert isinstance(result.masks, tuple)
        assert len(result.masks) == 2

        B = len(data["text"])
        for variation in result.perturbations:
            assert isinstance(variation, dict)
            assert len(variation["text"]) == B
            assert all(isinstance(t, str) for t in variation["text"])
        for mask in result.masks:
            assert isinstance(mask, np.ndarray)
            assert mask.dtype == bool
            assert mask.shape == (B,)
        # every sample yields exactly num_perturb real neighbours, so no slot is
        # padded and every mask is all-True.
        assert all(mask.tolist() == [True, True] for mask in result.masks)

    def test_perturbate_layout_is_transposed(self, monkeypatch):
        perturbator, wrapper = self._make_mock_neighbor_perturbator()
        data = {"text": ["a", "b"]}
        wrapper.get_embeddings.return_value = np.zeros((2, 5, 4), dtype=np.float32)
        # sample 0 overflows (only 1 of 3 neighbors), sample 1 returns all 3
        monkeypatch.setattr(
            perturbator,
            "_perturb_single_text",
            lambda text, embedding, n: ["a-0"] if text == "a" else ["b-0", "b-1", "b-2"],
        )

        result = perturbator.perturbate(data, num_perturb=3)

        # variation k groups sample i's k-th entry, empty if not modified
        assert result.perturbations[0]["text"] == ["a-0", "b-0"]
        assert result.perturbations[1]["text"] == ["", "b-1"]
        assert result.perturbations[2]["text"] == ["", "b-2"]

        # masks mark real vs padded
        assert result.masks[0].tolist() == [True, True]
        assert result.masks[1].tolist() == [False, True]
        assert result.masks[2].tolist() == [False, True]

    @pytest.mark.parametrize(
        ("num_perturb", "texts", "setup"),
        [
            # every sample yields fewer than num_perturb real neighbours
            (3, ["a", "b"], "no_neighbors"),
            # tokenization collapses to a single special token -> no selectable positions
            (2, ["a"], "single_token"),
        ],
        ids=["no-real-neighbors", "single-token-sequence"],
    )
    def test_perturbate_all_padded_when_no_full_neighbors(self, num_perturb, texts, setup, monkeypatch):
        # When a sample produces no real neighbours (or no perturbable positions
        # at all), every slot is padded with the original text and every mask is
        # False.
        perturbator, wrapper = self._make_mock_neighbor_perturbator()
        data = {"text": texts}
        wrapper.get_embeddings.return_value = np.zeros((len(texts), 5, 4), dtype=np.float32)
        if setup == "no_neighbors":
            monkeypatch.setattr(perturbator, "_perturb_single_text", lambda text, embedding, n: [])
        else:  # single_token: tokenize reduces to the special token (position 0),
            # which _select_positions must skip, leaving no positions to perturb.
            monkeypatch.setattr(perturbator, "_tokenize", lambda text: torch.tensor([[0]]))

        result = perturbator.perturbate(data, num_perturb=num_perturb)

        for k in range(num_perturb):
            # every slot holds the original text (padded), nothing is real
            assert result.perturbations[k]["text"] == [""] * len(texts)
            assert result.masks[k].tolist() == [False] * len(texts)

    def test_perturbate_raises_when_embeddings_count_mismatches_text(self, monkeypatch):
        # perturbate zips text and embeddings with strict=True: a length mismatch
        # must surface as an error rather than silently mispairing samples.
        perturbator, wrapper = self._make_mock_neighbor_perturbator()
        data = {"text": ["a", "b", "c"]}
        wrapper.get_embeddings.return_value = np.zeros((2, 5, 4), dtype=np.float32)
        perturbator._perturb_single_text = mock.Mock(return_value=["x"])

        with pytest.raises(ValueError):
            perturbator.perturbate(data, num_perturb=2)

    @pytest.mark.parametrize("num_perturb", [0, 1, 3, 7, 100, -5])
    def test_perturbate_num_perturb_boundaries(self, num_perturb, monkeypatch):
        # num_perturb == 0 (and negative) yields empty result lists without
        # mis-trimming; None is the default (100); positive values return exactly
        # that many perturbations/masks.
        expected = num_perturb
        perturbator, wrapper = self._make_mock_neighbor_perturbator()
        data = {"text": ["a", "b"]}
        wrapper.get_embeddings.return_value = np.zeros((2, 5, 4), dtype=np.float32)
        monkeypatch.setattr(
            perturbator,
            "_perturb_single_text",
            lambda text, embedding, n: [f"{text}-{k}" for k in range(n)],
        )

        result = perturbator.perturbate(data, num_perturb=num_perturb)

        if expected <= 0:
            assert result.perturbations == ()
            assert result.masks == ()
        else:
            assert len(result.perturbations) == expected
            assert len(result.masks) == expected
            for variation in result.perturbations:
                assert len(variation["text"]) == 2
                assert all(variation["text"][i].startswith(data["text"][i]) for i in range(2))
            assert all(mask.tolist() == [True, True] for mask in result.masks)

    def test_perturbate_empty_batch(self, monkeypatch):
        perturbator, wrapper = self._make_mock_neighbor_perturbator()
        data = {"text": []}
        wrapper.get_embeddings.return_value = np.zeros((0, 5, 4), dtype=np.float32)
        perturbator._perturb_single_text = mock.Mock()

        result = perturbator.perturbate(data, num_perturb=3)

        assert len(result.perturbations) == 3
        assert len(result.masks) == 3
        for variation in result.perturbations:
            assert variation["text"] == []
        for mask in result.masks:
            assert mask.shape == (0,)
        perturbator._perturb_single_text.assert_not_called()

    def test_perturbate_passes_sample_embedding_to_single_text(self, monkeypatch):
        # The embedding handed to _perturb_single_text must correspond to the
        # sample it is generating neighbours for.
        perturbator, wrapper = self._make_mock_neighbor_perturbator()
        data = {"text": ["sample-0", "sample-1"]}
        embeddings = np.zeros((2, 5, 4), dtype=np.float32)
        embeddings[0] = 1.0
        embeddings[1] = 2.0
        wrapper.get_embeddings.return_value = embeddings

        seen = {}
        monkeypatch.setattr(
            perturbator,
            "_perturb_single_text",
            lambda text, embedding, n: seen.setdefault(text, embedding.tolist()) or [text],
        )

        perturbator.perturbate(data, num_perturb=1)

        assert seen == {
            "sample-0": embeddings[0].tolist(),
            "sample-1": embeddings[1].tolist(),
        }

    def test_perturbate_fully_deterministic_with_end_to_end_fake_model(self):
        data = {"text": ["a short sentence", "another sentence here"]}

        def run(seed):
            perturbator, wrapper = self._make_mock_neighbor_perturbator(seed=seed, max_tokens_to_mask=2, top_k=4)
            logits = torch.rand(2, 6, 6, generator=torch.Generator().manual_seed(seed), dtype=torch.float32)
            wrapper.model.return_value.logits = logits
            # decode reflects the actual substituted tokens so different random
            # selections produce different flattened texts.
            wrapper.tokenizer.batch_decode.side_effect = lambda tensors, **kw: [
                f"row{r}-{int(tensors[r].sum())}" for r in range(len(tensors))
            ]
            wrapper.get_embeddings.return_value = np.random.default_rng(seed).uniform(size=(2, 6, 4)).astype(np.float32)
            return perturbator.perturbate(data, num_perturb=4)

        result1 = run(42)
        result2 = run(42)
        result3 = run(43)
        # same seed -> fully identical output (poses and texts)
        assert result1.perturbations == result2.perturbations
        assert all(np.array_equal(m1, m2) for m1, m2 in zip(result1.masks, result2.masks, strict=True))
        # different seed -> different selected tokens, so the text varies
        assert result1.perturbations != result3.perturbations

        # Real neighbour outputs: each variation groups one generated neighbour per
        # sample. Slots a real neighbour (mask True) must hold generated text that
        # differs from the input, and every sample is represented in every variation.
        for k in range(4):
            assert len(result1.perturbations[k]["text"]) == 2
            mask = result1.masks[k]
            # with top_k=4 over 2 sampled positions, most slots yield real neighbours
            assert mask.any()
            for i in range(2):
                if mask[i]:
                    assert result1.perturbations[k]["text"][i] != data["text"][i]


class TestHopSkipJumpPerturbator:
    """Basic interface tests for the HopSkipJump perturbator."""

    @staticmethod
    def _make_perturbator(n_iter: int = 2):
        """Build a HopSkipJumpPerturbator backed by a mocked label model wrapper.

        The model's ``get_predicted_labels`` is stubbed by the tests, so no real
        classifier is instantiated and no heavy computation is done.
        """
        model = mock.MagicMock()
        perturbator = HopSkipJumpPerturbator(
            model=model,
            norm="l2",
            targeted=True,
            n_iter=n_iter,
            initial_num_evals=4,
            max_num_evals=16,
            n_binary_search_steps=2,
            verbose=False,
        )
        return perturbator, model

    def _make_batch(self, batch_size: int = 2):
        # 4D tensors are required by the HSJA projection/epsilon code.
        x = torch.zeros(batch_size, 1, 2, 2)
        y = torch.zeros(batch_size)
        return (x, y)

    def test_perturbate_returns_single_datasetwise_variation_and_success_mask(self):
        perturbator, model = self._make_perturbator()
        data = self._make_batch(batch_size=2)
        target_label = 1

        # Make every queried point classified as the target: the attack succeeds trivially.
        model.get_predicted_labels.side_effect = lambda batch: np.full(len(batch[0]), target_label)

        result = perturbator.perturbate(data, target_label=target_label)

        assert len(result.perturbations) == 1
        assert len(result.masks) == 1
        assert result.masks[0].shape == (2,)
        # Every sample was successfully perturbed to the adversarial side.
        assert result.masks[0].all()
        assert result.perturbations[0][0].shape == data[0].shape

    def test_perturbate_accepts_resume_kwargs(self):
        # t_start / skip_final_search must remain available (used by the iterative caller).
        perturbator, model = self._make_perturbator()
        data = self._make_batch(batch_size=2)
        target_label = 1

        model.get_predicted_labels.side_effect = lambda batch: np.full(len(batch[0]), target_label)

        result = perturbator.perturbate(
            data,
            target_label=target_label,
            t_start=1,
            skip_final_search=True,
        )

        assert len(result.perturbations) == 1
        assert len(result.masks) == 1


class TestTextNeighborPerturbationFormat:
    @staticmethod
    def _char_neighbors(text: str, n: int) -> list[str]:
        """Deterministic pseudo-neighbors: replace one non-space char with ``"X"`` per candidate."""
        out: list[str] = []
        for idx, ch in enumerate(text):
            if ch == " ":
                continue
            out.append(text[:idx] + "X" + text[idx + 1 :])
            if len(out) == n:
                break
        return out

    @staticmethod
    def _count_diff(a: str, b: str) -> int:
        return sum(1 for ca, cb in zip(a, b, strict=True) if ca != cb)

    def _make(self, texts: list[str], num_perturb: int, monkeypatch):
        perturbator, wrapper = TestTextNeighborPerturbator._make_mock_neighbor_perturbator()
        # embeddings only need to be an iterable of the right length for the zip in perturbate.
        wrapper.get_embeddings.return_value = np.zeros((len(texts), 5, 4), dtype=np.float32)
        # discard the embedding argument that `perturbate` forwards to `_perturb_single_text`
        monkeypatch.setattr(
            perturbator, "_perturb_single_text", lambda text, embedding, n: self._char_neighbors(text, n)
        )
        return perturbator.perturbate({"text": texts}, num_perturb=num_perturb)

    def test_result_type_and_top_structure(self, monkeypatch):
        result = self._make(["foo", "bar"], num_perturb=3, monkeypatch=monkeypatch)

        assert isinstance(result, PerturbationResult)
        assert len(result.perturbations) == 3
        assert len(result.masks) == 3
        # one mask per variation
        assert len(result.perturbations) == len(result.masks)

    def test_each_variation_is_a_text_dataset_of_batch_length(self, monkeypatch):
        texts = ["foo", "bar", "foofoo"]
        result = self._make(texts, num_perturb=4, monkeypatch=monkeypatch)

        for k in range(4):
            variation = result.perturbations[k]
            assert isinstance(variation, dict)
            assert set(variation.keys()) == {"text"}
            assert isinstance(variation["text"], list)
            assert len(variation["text"]) == len(texts)
            assert all(isinstance(t, str) for t in variation["text"])
            mask = result.masks[k]
            assert isinstance(mask, np.ndarray)
            assert mask.dtype == bool
            assert mask.shape == (len(texts),)

    def test_mask_length_aligns_with_variation_length(self, monkeypatch):
        texts = ["one two three", "four five six"]
        result = self._make(texts, num_perturb=5, monkeypatch=monkeypatch)
        for k in range(5):
            assert result.masks[k].shape == (len(result.perturbations[k]["text"]),)
            assert len(result.perturbations[k]["text"]) == len(texts)

    def test_neighbors_align_with_their_own_input_sample(self, monkeypatch):
        # Distinct inputs with disjoint characters: if a variation for sample registered were
        # built from a *different* sample it would mismatch. Each neighbour must be derived from
        # the input text of the exact same position in the batch.
        texts = ["aaaaaa", "bbbbbb"]
        result = self._make(texts, num_perturb=4, monkeypatch=monkeypatch)

        for k in range(4):
            variation = result.perturbations[k]["text"]
            for i, orig in enumerate(texts):
                nb = variation[i]
                # same length, differs in exactly one character (the replaced one)
                assert len(nb) == len(orig)
                assert self._count_diff(nb, orig) == 1
                # alignment: the differing position is the only 'X', all other chars equal `orig`,
                # so `nb` can only have come from `orig` (its characters are unique per sample).
                assert nb.count("X") == 1

    def test_perturbations_transpose_layout_matches_per_sample_neighbors(self, monkeypatch):
        # Fully verify the (num_perturb, B) transpose: perturbations[k]["text"][i] equals the k-th
        # neighbour of sample i, and the masks transpose the per-sample realness accordingly.
        texts = ["abcde", "fghij"]
        n = 3
        result = self._make(texts, num_perturb=n, monkeypatch=monkeypatch)

        for i, orig in enumerate(texts):
            per_sample_neighbors = self._char_neighbors(orig, n)
            for k in range(n):
                assert result.perturbations[k]["text"][i] == per_sample_neighbors[k]
                # all slots are real neighbours here (enough candidates), so masks are all True
                assert bool(result.masks[k][i]) is True

    def test_padding_is_per_sample_independent(self, monkeypatch):
        # One sample ("abcd") has enough candidates, the other ("a ") has only 1. Padding must be
        # applied independently per sample, and a padded slot must hold *its own* original text
        # (no cross-sample bleed from the other sample in the batch).
        texts = ["abcd", "a "]
        n = 3
        result = self._make(texts, num_perturb=n, monkeypatch=monkeypatch)

        expected = [self._char_neighbors(t, n) for t in texts]
        for k in range(n):
            v = result.perturbations[k]["text"]
            m = result.masks[k]
            for i, _ in enumerate(texts):
                if k < len(expected[i]):
                    # real neighbour for sample i -> differs, marked True
                    assert v[i] == expected[i][k]
                    assert bool(m[i]) is True
                else:
                    # padded slot -> exactly this sample's original, marked False
                    assert v[i] == ""
                    assert bool(m[i]) is False

    def test_single_perturb_returns_single_variation(self, monkeypatch):
        result = self._make(["a sentence"], num_perturb=1, monkeypatch=monkeypatch)
        assert len(result.perturbations) == 1
        assert len(result.masks) == 1
        assert result.masks[0].shape == (1,)
        assert isinstance(result.perturbations[0]["text"][0], str)
