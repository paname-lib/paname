# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

import numpy as np
import pytest
import torch

from paname.extraction_techniques.reconstruction.utils import (
    clip_feature_cosine_similarity,
    find_near_duplicates,
    normalized_l2_distance,
    patched_l2_distance,
)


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

    def test_l2_distance_clip_features(self):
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

    def test_find_near_duplicates_large_input(self):
        input1 = np.random.rand(10, 3, 224, 224).astype(np.float32)
        out = find_near_duplicates(input1, threshold=0.5, features_based=True)
        assert isinstance(out, list)
        assert all(isinstance(pair, tuple) and len(pair) == 3 for pair in out)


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
        out = find_near_duplicates(input1, input2, threshold=0.5)
        assert isinstance(out, list)
        assert all(isinstance(pair, tuple) and len(pair) == 3 for pair in out)

    def test_find_near_duplicates_same_input(self):
        input1 = np.random.rand(10, 3, 224, 224).astype(np.float32)
        out = find_near_duplicates(input1, threshold=0.5)
        assert isinstance(out, list)
        assert all(isinstance(pair, tuple) and len(pair) == 3 for pair in out)

    def test_find_near_duplicates_large_input(self):
        input1 = np.random.rand(10, 3, 224, 224).astype(np.float32)
        out = find_near_duplicates(input1, threshold=0.5, features_based=True)
        assert isinstance(out, list)
        assert all(isinstance(pair, tuple) and len(pair) == 3 for pair in out)
