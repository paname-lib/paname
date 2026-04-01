# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

"""Signal extraction for PyTorch classifiers."""

from typing import Callable, Optional

import numpy as np
import torch

from paname.perturbator.utils.lp import lp_distance


def get_gradient_estimate_wrt_input(
    x_orig: torch.Tensor,
    x_boundary: torch.Tensor,
    phi: Callable,
    num_evals: int,
    norm: str | int | float,
    gamma: float = 1.0,
    delta: Optional[float] = None,
    use_baseline: bool = True,
    clip_min: Optional[float] = None,
    clip_max: Optional[float] = None,
):

    # TODO: Check arguments coherence and parse norm (convert to str in ['l2','linf'])
    # TODO: extend the function to cover other input types (eg. np arrays)

    """Computes a gradient estimation wrt to each sample in the batch using the Monte Carlo estimate
    as adopted in the paper arxiv:1904.02144
    -------
    gradient_estimate : dictionnary with raw gradient estimate, l2 direction, linf direction and number
    of queries (useful for the MIA attack).

    """
    # Create a specific object that represents gradient estimations that are returned?
    # Return only raw gradients and seperate grad directions from the main class estimator ??

    device = x_boundary.device
    dtype = x_boundary.dtype
    N = x_boundary.shape[0]  # batch size
    feature_shape = x_boundary.shape[1:]  # (C, H, W) if images
    d = x_boundary[0].numel()

    if delta is not None:
        delta_n = torch.full((N,), float(delta), dtype=dtype, device=device)

    dist_n = lp_distance(x_boundary, x_orig, norm, batched=True).to(dtype)  # type: ignore

    if norm in ["l2", 2]:
        # delta_n = np.sqrt(d) * theta * dist_post_update : theta = gamma * d^(-q-1), q = 1- 1/p
        delta_n = 10.0 * gamma * dist_n / d
    elif norm in ["linf", np.inf]:
        delta_n = gamma * dist_n / d

    # Sample #num_evals unit vectors per sample (B samples)
    U_flat = torch.randn(N * num_evals, d, device=device, dtype=dtype)
    u_norms = torch.linalg.norm(U_flat, dim=1, keepdim=True)
    U_flat = U_flat / (u_norms + 1e-12)
    U = U_flat.reshape(N, num_evals, d)

    x_flat = x_boundary.reshape(N, 1, d)
    delta_exp = delta_n.reshape(N, 1, 1)  # type: ignore
    X_flat = x_flat + delta_exp * U
    X_batch = X_flat.reshape(N * num_evals, *feature_shape)  # (N*B, C, H, W) if images

    if clip_min is not None or clip_max is not None:
        X_batch = torch.clamp(X_batch, clip_min, clip_max)

    decisions = phi(X_batch)
    decisions = decisions.float().reshape(N, num_evals)

    if use_baseline:
        phi_tield = decisions.mean(dim=1, keepdim=True)
        weights = decisions - phi_tield
        raw_flat = (weights.unsqueeze(-1) * U).sum(dim=1) / (num_evals - 1)
    else:
        raw_flat = (decisions.unsqueeze(-1) * U).sum(dim=1) / num_evals

    raw = raw_flat.reshape(N, *feature_shape)

    raw_norms = torch.linalg.norm(raw_flat, dim=1, keepdim=True)
    safe_norms = raw_norms.clamp(min=1e-12)

    direction_l2 = (raw_flat / safe_norms).reshape(N, *feature_shape)

    direction_linf = torch.sign(raw)
    return (raw_norms, direction_l2, direction_linf)
