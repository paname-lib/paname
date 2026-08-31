# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Unit tests for lp_distance."""

import numpy as np
import pytest
import torch
from paname_core.perturbators.utils.lp import lp_distance


@pytest.mark.parametrize("norm", ["l2", "L2", 2])
def test_l2_batched_numpy(norm):
    x = np.array([[0.0, 0.0], [1.0, 1.0]])
    y = np.array([[3.0, 4.0], [1.0, 1.0]])

    result = lp_distance(x, y, norm=norm, batched=True)

    np.testing.assert_allclose(result, [5.0, 0.0])


@pytest.mark.parametrize("norm", ["linf", "Linf", np.inf])
def test_linf_batched_numpy(norm):
    x = np.array([[0.0, 0.0], [1.0, 1.0]])
    y = np.array([[3.0, 4.0], [1.0, 5.0]])

    result = lp_distance(x, y, norm=norm, batched=True)

    np.testing.assert_allclose(result, [4.0, 4.0])


def test_l2_unbatched_numpy():
    x = np.array([0.0, 0.0])
    y = np.array([3.0, 4.0])

    result = lp_distance(x, y, norm="l2", batched=False)

    np.testing.assert_allclose(result, 5.0)


def test_linf_unbatched_numpy():
    x = np.array([0.0, 0.0, 1.0])
    y = np.array([3.0, 4.0, 1.0])

    result = lp_distance(x, y, norm="linf", batched=False)

    np.testing.assert_allclose(result, 4.0)


@pytest.mark.parametrize("norm", ["l2", "L2", 2])
def test_l2_batched_torch(norm):
    x = torch.tensor([[0.0, 0.0], [1.0, 1.0]])
    y = torch.tensor([[3.0, 4.0], [1.0, 1.0]])

    result = lp_distance(x, y, norm=norm, batched=True)
    assert isinstance(result, torch.Tensor)
    assert torch.allclose(result, torch.tensor([5.0, 0.0]))


@pytest.mark.parametrize("norm", ["linf", "Linf", torch.inf])
def test_linf_batched_torch(norm):
    x = torch.tensor([[0.0, 0.0], [1.0, 1.0]])
    y = torch.tensor([[3.0, 4.0], [1.0, 5.0]])

    result = lp_distance(x, y, norm=norm, batched=True)

    assert isinstance(result, torch.Tensor)
    assert torch.allclose(result, torch.tensor([4.0, 4.0]))


def test_l2_unbatched_torch():
    x = torch.tensor([0.0, 0.0])
    y = torch.tensor([3.0, 4.0])

    result = lp_distance(x, y, norm="l2", batched=False)

    assert isinstance(result, torch.Tensor)
    assert torch.allclose(result, torch.tensor(5.0))


def test_linf_unbatched_torch():
    x = torch.tensor([0.0, 0.0, 1.0])
    y = torch.tensor([3.0, 4.0, 1.0])

    result = lp_distance(x, y, norm="linf", batched=False)

    assert isinstance(result, torch.Tensor)
    assert torch.allclose(result, torch.tensor(4.0))


def test_unsupported_type_raises():
    with pytest.raises(TypeError, match="Unsupported type"):
        lp_distance([0.0, 0.0], [3.0, 4.0], norm="l2")  # type: ignore[reportArgumentType]


def test_mismatched_framework_raises():
    x = np.array([0.0, 0.0])
    y = torch.tensor([3.0, 4.0])

    with pytest.raises(TypeError, match="must be the same type"):
        lp_distance(x, y, norm="l2")


def test_mismatched_shape_raises():
    x = np.array([[0.0, 0.0]])
    y = np.array([[3.0, 4.0, 5.0]])

    with pytest.raises(ValueError, match="must have the same shape"):
        lp_distance(x, y, norm="l2")


def test_mismatched_dtype_raises():
    x = np.array([0, 0], dtype=np.int8)
    y = np.array([3.0, 4.0], dtype=np.float64)

    with pytest.raises(AssertionError, match="dtype mismatch"):
        lp_distance(x, y, norm="l2")


def test_unsupported_norm_raises():
    x = np.array([0.0, 0.0])
    y = np.array([3.0, 4.0])

    with pytest.raises(ValueError, match="norm is not supported"):
        lp_distance(x, y, norm="l3")
