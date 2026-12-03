# SPDX-FileCopyrightText: 2026 PANAME Consortium (ANSSI, CNIL, Inria and PEReN)
#
# SPDX-License-Identifier: MIT


"""Framework-agnostic Lp distance computation.

This module provides :func:`lp_distance`, which computes the Lp distance (``l2``
or ``linf``) between two arrays of equal shape, supporting both NumPy and
PyTorch inputs.
"""

import numpy as np
import torch


def lp_distance(
    x: np.ndarray | torch.Tensor,
    y: np.ndarray | torch.Tensor,
    norm: int | float | str,
    batched: bool = True,
) -> np.ndarray | torch.Tensor:
    """Framework agnostic function that computes the Lp distance between two vectors: x and y.

    Parameters
    ----------
    x : np.ndarray or torch.Tensor
        Must be the same type or dtype compatible and identical in shape.
    y : np.ndarray or torch.Tensor
        Must be the same type or dtype compatible and identical in shape.
    norm: int | float | str
        Accepted norms are:
            `l2` or 2 for Euclidean distance.
            `linf`, np.inf or math.inf for Tchebychev distance.
    batched: bool
        If distance should be batched (computed per sample) or reduced (inputs are not batches).
    Returns
    -------
    computed_distance : float or array (if batched)
    """

    x_is_np = isinstance(x, np.ndarray)
    y_is_np = isinstance(y, np.ndarray)
    x_is_torch = isinstance(x, torch.Tensor)
    y_is_torch = isinstance(y, torch.Tensor)

    if not (x_is_np or x_is_torch) or not (y_is_np or y_is_torch):
        raise TypeError("Unsupported type for x or/and y. Only numpy.ndarray and torch.Tensor are supported.")

    if x_is_np != y_is_np:
        raise TypeError(
            "x and y must be the same type, got "
            f"{type(x).__name__} and {type(y).__name__}. "
            "Convert them to the same framework before calling lp_distance."
        )

    if x.shape != y.shape:
        raise ValueError(f"x and y must have the same shape, got {x.shape} vs {y.shape}.")

    assert x.dtype == y.dtype, f"dtype mismatch: {x.dtype} vs {y.dtype}"

    if norm in ["l2", "L2", 2]:
        norm_str = "l2"
    elif norm in ["linf", "Linf", np.inf, torch.inf]:
        norm_str = "linf"
    else:
        raise ValueError(f"{norm} norm is not supported by lp_distance.")

    def _lp_torch(x, y, norm_str: str, batched: bool):

        diff = (
            (x - y).reshape(x.shape[0], -1) if batched else (x - y).reshape(-1)
        )  # Currently only supports distance btw arrays of identical shapes

        if norm_str == "l2":
            return torch.linalg.norm(diff.float(), ord=2, dim=-1)
        elif norm_str == "linf":
            return diff.abs().max(dim=-1).values
        else:
            raise NotImplementedError

    def _lp_numpy(x, y, norm_str: str, batched: bool):

        diff = (x - y).reshape(x.shape[0], -1) if batched else (x - y).ravel()

        if norm_str == "l2":
            return np.linalg.norm(diff, ord=2, axis=-1)
        elif norm_str == "linf":
            return np.max(np.abs(diff), axis=-1)
        else:
            raise NotImplementedError

    if x_is_torch:
        return _lp_torch(x, y, norm_str, batched)

    else:
        return _lp_numpy(x, y, norm_str, batched)
