# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

import numpy as np
import pytest
import torch

from paname.extraction_techniques.reconstruction.utils import (
    clip_feature_cosine_similarity,
    find_near_duplicates,
    group_near_duplicates,
    normalized_l2_distance,
    patched_l2_distance,
)


requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA device")


class TestNormalizedL2DistanceHelper:

    def test_numpy_inputs_accepted(self):
        input1 = np.random.rand(3, 224, 224).astype(np.float32)
        input2 = np.random.rand(3, 224, 224).astype(np.float32)
        out = normalized_l2_distance(input1, input2)
        assert isinstance(out, np.ndarray)

    def test_torch_inputs_accepted(self):
        input1 = torch.rand(3, 224, 224)
        input2 = torch.rand(3, 224, 224)
        out = normalized_l2_distance(input1, input2)
        assert isinstance(out, torch.Tensor)

    def test_raises_typeerror_on_different_input_types(self):
        input1 = np.random.rand(3, 224, 224).astype(np.float32)
        input2 = torch.rand(3, 224, 224)
        with pytest.raises(TypeError):
            normalized_l2_distance(input1, input2)

    def test_raises_valueerror_on_different_input_shapes(self):
        input1 = np.random.rand(1, 3, 300, 224).astype(np.float32)
        input2 = np.random.rand(2, 3, 224, 224).astype(np.float32)
        with pytest.raises(ValueError):
            normalized_l2_distance(input1, input2)

    def test_l2_distance_computation_determinism(self):
        input1 = np.random.rand(3, 224, 224).astype(np.float32)
        input2 = np.random.rand(3, 224, 224).astype(np.float32)
        out_numpy = normalized_l2_distance(input1, input2)

        input1_torch = torch.Tensor(input1)
        input2_torch = torch.Tensor(input2)
        out_torch = normalized_l2_distance(input1_torch, input2_torch)

        assert np.isclose(out_numpy, out_torch.item(), atol=1e-5)

    def test_l2_distance_computation_batched_inputs(self):
        input1 = np.random.rand(2, 3, 224, 224).astype(np.float32)
        input2 = np.random.rand(2, 3, 224, 224).astype(np.float32)
        out = normalized_l2_distance(input1, input2)
        assert isinstance(out, np.ndarray)
        assert out.shape == (2, 2)

        input1 = np.random.rand(2, 3, 224, 224).astype(np.float32)
        input2 = np.random.rand(4, 3, 224, 224).astype(np.float32)
        out = normalized_l2_distance(input1, input2)
        assert isinstance(out, np.ndarray)
        assert out.shape == (2, 4)

    def test_l2_distance_computation_value(self):
        input1 = np.random.rand(1, 3, 224, 224).astype(np.float32)
        input2 = np.random.rand(1, 3, 224, 224).astype(np.float32)
        out = normalized_l2_distance(input1, input2)
        distance = input1 - input2
        out_manual = distance.astype(np.float32) ** 2
        out_manual /= 3 * 224 * 224
        out_manual = np.sqrt(out_manual.sum(axis=(1, 2, 3)))
        assert np.isclose(out_manual, out, atol=1e-5).all()

    def test_raises_valueerror_on_non_normalised_inputs(self):
        input1 = np.random.randn(1, 3, 224, 224).astype(np.float32)
        input2 = np.random.rand(2, 3, 224, 224).astype(np.float32)
        with pytest.raises(ValueError):
            normalized_l2_distance(input1, input2)

    def test_identical_inputs_have_zero_distance(self):
        input1 = np.random.rand(3, 224, 224).astype(np.float32)
        input2 = input1.copy()
        out = normalized_l2_distance(input1, input2)
        assert np.isclose(out, 0.0, atol=1e-5)

    def test_distance_is_symmetric(self):
        input1 = np.random.rand(3, 224, 224).astype(np.float32)
        input2 = np.random.rand(3, 224, 224).astype(np.float32)
        out1 = normalized_l2_distance(input1, input2)
        out2 = normalized_l2_distance(input2, input1)
        assert np.isclose(out1, out2, atol=1e-5)

    def test_distance_is_non_negative(self):
        input1 = np.random.rand(3, 224, 224).astype(np.float32)
        input2 = np.random.rand(3, 224, 224).astype(np.float32)
        out = normalized_l2_distance(input1, input2)
        assert (out >= 0).all()

    def test_find_near_duplicates_different_inputs(self):
        input1 = np.random.rand(10, 3, 224, 224).astype(np.float32)
        input2 = np.random.rand(15, 3, 224, 224).astype(np.float32)
        out = find_near_duplicates(input1, input2, threshold=0.5)
        assert isinstance(out, list)
        assert all(isinstance(pair, tuple) and len(pair) == 3 for pair in out)

    def test_find_near_duplicates_same_input(self):
        input1 = np.random.rand(10, 3, 224, 224).astype(np.float32)
        out = find_near_duplicates(input1, threshold=0.5)
        assert isinstance(out, list)
        assert all(isinstance(pair, tuple) and len(pair) == 3 for pair in out)


class TestGroupNearDuplicatesHelper:

    def test_empty_pairs_returns_empty_dict(self):
        assert group_near_duplicates([]) == {}

    def test_single_pair_maps_both_directions(self):
        out = group_near_duplicates([(1, 2, 0.1)])
        assert out == {1: [2], 2: [1]}

    def test_shared_neighbor_grouped_per_index(self):
        out = group_near_duplicates([(1, 2, 0.1), (1, 3, 0.2)])
        assert out[1] == [2, 3]
        assert out[2] == [1]
        assert out[3] == [1]

    def test_indices_absent_from_pairs_are_not_included(self):
        out = group_near_duplicates([(1, 2, 0.1)])
        assert 4 not in out


class TestClipDistanceHelper:
    def test_clip_features_distance_shape(self):
        input1 = np.random.rand(2, 3, 224, 224).astype(np.float32)
        input2 = np.random.rand(2, 3, 224, 224).astype(np.float32)
        out = clip_feature_cosine_similarity(input1, input2)
        assert isinstance(out, np.ndarray)
        assert out.shape == (2, 2)

        input1 = np.random.rand(2, 3, 224, 224).astype(np.float32)
        input2 = np.random.rand(4, 3, 224, 224).astype(np.float32)
        out = clip_feature_cosine_similarity(input1, input2)
        assert isinstance(out, np.ndarray)
        assert out.shape == (2, 4)

    def test_find_near_duplicates_output_format(self):
        input1 = np.random.rand(10, 3, 224, 224).astype(np.float32)
        out = find_near_duplicates(input1, threshold=0.5, norm_fn=clip_feature_cosine_similarity)
        assert isinstance(out, list)
        assert all(isinstance(pair, tuple) and len(pair) == 3 for pair in out)

    def test_cpu_tensors_work_with_auto_device_on_cuda_machine(self):
        input1 = torch.rand(2, 3, 224, 224)  # deliberately left on CPU
        input2 = torch.rand(3, 3, 224, 224)  # deliberately left on CPU

        out = clip_feature_cosine_similarity(input1, input2, device="auto")

        assert isinstance(out, torch.Tensor)
        assert out.shape == (2, 3)
        assert not out.isnan().any()

    @requires_cuda
    def test_cuda_inputs_produce_valid_similarity_matrix(self):
        input1 = torch.rand(2, 3, 224, 224, device="cuda")
        input2 = torch.rand(3, 3, 224, 224, device="cuda")

        out = clip_feature_cosine_similarity(input1, input2, device="cuda")

        assert isinstance(out, torch.Tensor)
        assert out.shape == (2, 3)
        assert not out.isnan().any()

    def test_non_224_input_is_resized_and_produces_valid_output(self):
        input1 = np.random.rand(2, 3, 96, 96).astype(np.float32)
        input2 = np.random.rand(2, 3, 96, 96).astype(np.float32)

        out = clip_feature_cosine_similarity(input1, input2, device="cpu")

        assert isinstance(out, np.ndarray)
        assert out.shape == (2, 2)
        assert not np.isnan(out).any()


class TestPatchedL2DistanceHelper:

    def test_numpy_inputs_accepted(self):
        input1 = np.random.rand(3, 256, 256).astype(np.float32)
        input2 = np.random.rand(3, 256, 256).astype(np.float32)
        out = patched_l2_distance(input1, input2)
        assert isinstance(out, np.ndarray)

    def test_torch_inputs_accepted(self):
        input1 = torch.rand(3, 256, 256)
        input2 = torch.rand(3, 256, 256)
        out = patched_l2_distance(input1, input2)
        assert isinstance(out, torch.Tensor)

    def test_raises_typeerror_on_different_input_types(self):
        input1 = np.random.rand(3, 256, 256).astype(np.float32)
        input2 = torch.rand(3, 256, 256)
        with pytest.raises(TypeError):
            patched_l2_distance(input1, input2)

    def test_raises_typeerror_on_non_dividable_inputs(self):
        input1 = torch.rand(3, 224, 224)
        input2 = torch.rand(3, 224, 224)
        with pytest.raises(ValueError):
            patched_l2_distance(input1, input2)

    def test_raises_valueerror_on_different_input_shapes(self):
        input1 = np.random.rand(1, 3, 256, 256).astype(np.float32)
        input2 = np.random.rand(2, 3, 384, 384).astype(np.float32)
        with pytest.raises(ValueError):
            patched_l2_distance(input1, input2)

    def test_l2_distance_computation_determinism(self):
        input1 = np.random.rand(3, 256, 256).astype(np.float32)
        input2 = np.random.rand(3, 256, 256).astype(np.float32)
        out_numpy = patched_l2_distance(input1, input2)

        input1_torch = torch.Tensor(input1)
        input2_torch = torch.Tensor(input2)
        out_torch = patched_l2_distance(input1_torch, input2_torch)

        assert np.isclose(out_numpy, out_torch.item(), atol=1e-5)

    def test_l2_distance_computation_batched_inputs(self):
        input1 = np.random.rand(2, 3, 256, 256).astype(np.float32)
        input2 = np.random.rand(2, 3, 256, 256).astype(np.float32)
        out = patched_l2_distance(input1, input2)
        assert isinstance(out, np.ndarray)
        assert out.shape == (2, 2)

        input1 = np.random.rand(2, 3, 256, 256).astype(np.float32)
        input2 = np.random.rand(4, 3, 256, 256).astype(np.float32)
        out = patched_l2_distance(input1, input2)
        assert isinstance(out, np.ndarray)
        assert out.shape == (2, 4)

    def test_l2_distance_computation_value(self):
        p = 128
        nh = nw = 256 // p
        patch_dim = 3 * p * p

        input1 = np.random.rand(1, 3, 256, 256).astype(np.float32)
        input2 = np.random.rand(1, 3, 256, 256).astype(np.float32)
        out = patched_l2_distance(input1, input2)

        # split into patches: (1, n_patches, C, p, p)
        x1_p = input1.reshape(1, 3, nh, p, nw, p).transpose(0, 2, 4, 1, 3, 5).reshape(1, nh * nw, 3, p, p)
        x2_p = input2.reshape(1, 3, nh, p, nw, p).transpose(0, 2, 4, 1, 3, 5).reshape(1, nh * nw, 3, p, p)
        diff = x1_p[0] - x2_p[0]  # (n_patches, C, p, p)
        patch_dists = np.sqrt((diff**2).sum(axis=(1, 2, 3))) / patch_dim**0.5
        out_manual = patch_dists.max()

        assert np.isclose(out_manual, out[0, 0], atol=1e-5)

    def test_raises_valueerror_on_non_normalised_inputs(self):
        input1 = np.random.randn(1, 3, 256, 256).astype(np.float32)
        input2 = np.random.rand(2, 3, 256, 256).astype(np.float32)
        with pytest.raises(ValueError):
            patched_l2_distance(input1, input2)

    def test_identical_inputs_have_zero_distance(self):
        input1 = np.random.rand(3, 256, 256).astype(np.float32)
        input2 = input1.copy()
        out = patched_l2_distance(input1, input2)
        assert np.isclose(out, 0.0, atol=1e-5)

    def test_distance_is_symmetric(self):
        input1 = np.random.rand(3, 256, 256).astype(np.float32)
        input2 = np.random.rand(3, 256, 256).astype(np.float32)
        out1 = patched_l2_distance(input1, input2)
        out2 = patched_l2_distance(input2, input1)
        assert np.isclose(out1, out2, atol=1e-5)

    def test_distance_is_non_negative(self):
        input1 = np.random.rand(3, 256, 256).astype(np.float32)
        input2 = np.random.rand(3, 256, 256).astype(np.float32)
        out = patched_l2_distance(input1, input2)
        assert (out >= 0).all()

    def test_find_near_duplicates_different_inputs(self):
        input1 = np.random.rand(10, 3, 256, 256).astype(np.float32)
        input2 = np.random.rand(15, 3, 256, 256).astype(np.float32)
        out = find_near_duplicates(input1, input2, threshold=0.5, norm_fn=patched_l2_distance)
        assert isinstance(out, list)
        assert all(isinstance(pair, tuple) and len(pair) == 3 for pair in out)

    def test_find_near_duplicates_same_input(self):
        input1 = np.random.rand(10, 3, 256, 256).astype(np.float32)
        out = find_near_duplicates(input1, threshold=0.5, norm_fn=patched_l2_distance)
        assert isinstance(out, list)
        assert all(isinstance(pair, tuple) and len(pair) == 3 for pair in out)
        assert len(out) > 10  # at least the 10 identical pairs (i, i) should be found

    def test_numpy_parallel_matches_sequential(self):
        rng = np.random.default_rng(0)
        x1 = rng.random((2, 3, 8, 8), dtype=np.float64).astype(np.float32)
        x2 = rng.random((3, 3, 8, 8), dtype=np.float64).astype(np.float32)

        sequential = patched_l2_distance(x1, x2, patch_size=4, parallel=False)
        parallel = patched_l2_distance(x1, x2, patch_size=4, parallel=True)

        assert isinstance(sequential, np.ndarray)
        assert isinstance(parallel, np.ndarray)
        assert sequential.shape == (2, 3)
        assert parallel.shape == (2, 3)
        np.testing.assert_allclose(parallel, sequential, rtol=1e-4, atol=1e-5)

    def test_torch_parallel_matches_sequential(self):
        torch.manual_seed(0)
        x1 = torch.rand(2, 3, 8, 8)
        x2 = torch.rand(3, 3, 8, 8)

        sequential = patched_l2_distance(x1, x2, patch_size=4, parallel=False, device="cpu")
        parallel = patched_l2_distance(x1, x2, patch_size=4, parallel=True, device="cpu")

        assert sequential.shape == (2, 3)
        assert parallel.shape == (2, 3)
        torch.testing.assert_close(parallel, sequential, rtol=1e-4, atol=1e-5)

    @requires_cuda
    def test_auto_device_resolves_for_clip_preload_on_cuda(self):
        x1 = torch.rand(4, 3, 224, 224, device="cuda")

        out = find_near_duplicates(
            x1,
            norm_fn=clip_feature_cosine_similarity,
            similarity_based=True,
            threshold=0.99,  # high threshold, we only care that it runs
            batch_size=2,
        )

        assert isinstance(out, list)

    @requires_cuda
    def test_explicit_cuda_device_works_for_clip_preload(self):
        x1 = torch.rand(4, 3, 224, 224, device="cuda")

        out = find_near_duplicates(
            x1,
            norm_fn=clip_feature_cosine_similarity,
            similarity_based=True,
            threshold=0.99,
            batch_size=2,
            device="cuda",
        )

        assert isinstance(out, list)
