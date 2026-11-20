# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Unit tests for the reconstruction distance helpers (ported from MR !173)."""

import numpy as np
import pytest
import torch

from paname.extraction_techniques.reconstruction.utils import normalized_l2_distance, patched_l2_distance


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

    def test_raises_valueerror_on_non_dividable_inputs(self):
        input1 = torch.rand(3, 224, 224)
        input2 = torch.rand(3, 224, 224)
        with pytest.raises(ValueError, match="divisible by patch_size"):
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

    def test_range_check_names_nan_tainted_input(self):
        x1 = np.random.rand(1, 3, 8, 8).astype(np.float32)
        x1[0, 0, 0, 0] = np.nan
        x2 = np.random.rand(1, 3, 8, 8).astype(np.float32)

        with pytest.raises(ValueError, match="x1"):
            patched_l2_distance(x1, x2, patch_size=4)

    def test_range_check_names_both_out_of_range_inputs(self):
        x1 = np.random.rand(1, 3, 8, 8).astype(np.float32) * 2.0
        x2 = np.random.rand(1, 3, 8, 8).astype(np.float32)
        x2[0, 0, 0, 0] = -0.5

        with pytest.raises(ValueError, match=r"x1 .* and x2 .*"):
            patched_l2_distance(x1, x2, patch_size=4)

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

    def test_numpy_parallel_matches_sequential(self):
        rng = np.random.default_rng(0)
        x1 = rng.random((2, 3, 8, 8), dtype=np.float64).astype(np.float32)
        x2 = rng.random((3, 3, 8, 8), dtype=np.float64).astype(np.float32)

        # An early_exiting_threshold is required to force the sequential loop; without one,
        # parallel=False is coerced to the parallel path and this would compare it to itself.
        sequential = patched_l2_distance(x1, x2, patch_size=4, parallel=False, early_exiting_threshold=float("inf"))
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

        # See the numpy twin: the threshold is what makes the sequential branch actually run.
        sequential = patched_l2_distance(
            x1, x2, patch_size=4, parallel=False, device="cpu", early_exiting_threshold=float("inf")
        )
        parallel = patched_l2_distance(x1, x2, patch_size=4, parallel=True, device="cpu")

        assert sequential.shape == (2, 3)
        assert parallel.shape == (2, 3)
        torch.testing.assert_close(parallel, sequential, rtol=1e-4, atol=1e-5)

    def test_numpy_parallel_accepts_float16_batched(self):
        rng = np.random.default_rng(0)
        x1 = rng.random((2, 3, 8, 8), dtype=np.float64).astype(np.float16)
        x2 = rng.random((2, 3, 8, 8), dtype=np.float64).astype(np.float16)

        out = patched_l2_distance(x1, x2, patch_size=4, parallel=True)

        reference = patched_l2_distance(x1.astype(np.float32), x2.astype(np.float32), patch_size=4, parallel=True)
        assert out.shape == (2, 2)
        np.testing.assert_allclose(out, reference, rtol=1e-2, atol=1e-3)

    def test_numpy_parallel_accepts_uint8_batched(self):
        rng = np.random.default_rng(1)
        x1 = (rng.random((2, 3, 8, 8)) > 0.5).astype(np.uint8)
        x2 = (rng.random((2, 3, 8, 8)) > 0.5).astype(np.uint8)

        out = patched_l2_distance(x1, x2, patch_size=4, parallel=True)

        reference = patched_l2_distance(x1.astype(np.float32), x2.astype(np.float32), patch_size=4, parallel=True)
        assert out.shape == (2, 2)
        np.testing.assert_allclose(out, reference, rtol=1e-6, atol=1e-7)

    def test_numpy_sequential_early_exit_with_finite_threshold(self):
        rng = np.random.default_rng(0)
        base = rng.random((1, 3, 8, 8), dtype=np.float64).astype(np.float32)
        near = base.copy()
        near[0, 0, 7, 7] *= 0.9  # small perturbation confined to the last patch (1, 1)
        x1 = np.concatenate([near, rng.random((2, 3, 8, 8), dtype=np.float64).astype(np.float32)])
        x2 = base

        sequential = patched_l2_distance(x1, x2, patch_size=4, parallel=False, early_exiting_threshold=0.2)
        parallel = patched_l2_distance(x1, x2, patch_size=4, parallel=True)

        # While one pair stays below the threshold, exiting must not trigger: the near-duplicate
        # pair has to match the full parallel computation.
        assert sequential[0, 0] == pytest.approx(parallel[0, 0], abs=1e-6)
        assert 0 < sequential[0, 0] < 0.2
        # Random pairs are well above the threshold on every patch.
        assert (sequential[1:, 0] > 0.2).all()
        # Sequential accumulation is a lower bound of the full maximum.
        assert (sequential <= parallel + 1e-6).all()

    def test_torch_sequential_early_exit_with_finite_threshold(self):
        torch.manual_seed(0)
        base = torch.rand(1, 3, 8, 8)
        near = base.clone()
        near[0, 0, 7, 7] *= 0.9  # small perturbation confined to the last patch (1, 1)
        x1 = torch.cat([near, torch.rand(2, 3, 8, 8)])
        x2 = base

        sequential = patched_l2_distance(
            x1, x2, patch_size=4, parallel=False, device="cpu", early_exiting_threshold=0.2
        )
        parallel = patched_l2_distance(x1, x2, patch_size=4, parallel=True, device="cpu")

        assert sequential[0, 0].item() == pytest.approx(parallel[0, 0].item(), abs=1e-6)
        assert 0 < sequential[0, 0].item() < 0.2
        assert (sequential[1:, 0] > 0.2).all()
        assert (sequential <= parallel + 1e-6).all()

    def test_numpy_sequential_early_exit_fires(self):
        rng = np.random.default_rng(2)
        x1 = rng.random((3, 3, 8, 8), dtype=np.float64).astype(np.float32)
        x2 = rng.random((1, 3, 8, 8), dtype=np.float64).astype(np.float32)

        sequential = patched_l2_distance(x1, x2, patch_size=4, parallel=False, early_exiting_threshold=0.2)
        parallel = patched_l2_distance(x1, x2, patch_size=4, parallel=True)

        # All pairs exceed the threshold on the very first patch, so the loop must stop there:
        # the sequential result equals the first-patch-only distance, not the full maximum.
        first_patch = np.linalg.norm(
            x1[:, :, :4, :4].reshape(3, -1).astype(np.float32) - x2[:, :, :4, :4].reshape(1, -1).astype(np.float32),
            axis=1,
        ) / np.sqrt(3 * 4 * 4)
        np.testing.assert_allclose(sequential, first_patch.reshape(3, 1), rtol=1e-4, atol=1e-5)
        # And the truncated values stay below the full parallel distances.
        assert (sequential <= parallel).all()

    def test_raises_valueerror_when_parallel_with_early_exiting_threshold(self):
        x1 = torch.rand(3, 8, 8)
        x2 = torch.rand(3, 8, 8)
        with pytest.raises(ValueError, match="cannot be used together"):
            patched_l2_distance(x1, x2, patch_size=4, parallel=True, early_exiting_threshold=0.5)
