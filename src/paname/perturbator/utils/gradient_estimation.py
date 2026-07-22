# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense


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
    max_batch_size = 256,
):

    # TODO: extend the function to cover other input types (eg. np arrays)

    """Estimate the gradient of the decision boundary w.r.t. the input for a batch of samples.

    Uses the Monte Carlo score-function estimator from HopSkipJump (arxiv:1904.02144, Algorithm 2).
    For each sample, ``num_evals`` random unit-sphere directions are drawn around ``x_boundary``
    and queried through the boundary oracle ``phi``. The resulting binary decisions are aggregated
    into a raw gradient estimate, from which both an L2 and an L∞ update direction are derived.

    Args:
        x_orig: Clean original samples, shape ``(N, C, H, W)``. Used to compute the
            distance ``dist(x_boundary, x_orig)`` which scales the perturbation radius ``delta``.
        x_boundary: Current boundary points (one per sample), shape ``(N, C, H, W)``.
            Random directions are centred here.
        phi: Boundary oracle — callable that takes a batch of images of shape ``(M, C, H, W)``
            and returns a float/bool tensor of shape ``(M,)``, where ``1`` (or ``True``) means
            the sample is on the adversarial side of the boundary.
        num_evals: Number of random directions (unit vectors) to sample per input for the Monte
            Carlo estimate.
        norm: Lp norm used to measure distances. Accepted values:
            ``"l2"`` / ``2`` or ``"linf"`` / ``np.inf``.
        gamma: Scaling coefficient for the automatic ``delta`` computation (default ``1.0``).
            Ignored when ``delta`` is provided explicitly.
        delta: Fixed perturbation radius. When ``None`` (default),
            ``delta`` is computed automatically from ``norm``, ``gamma``, and the current distance.
        use_baseline: If ``True`` (default), subtract the mean decision value as a control-variate
            baseline to reduce variance of the estimator.
        clip_min: Optional lower bound for clipping perturbed samples before querying ``phi``.
        clip_max: Optional upper bound for clipping perturbed samples before querying ``phi``.
        max_batch_size: default 256, enables batching the evaluation to prevent GPU OOM

    Returns:
        A tuple ``(raw_norms, direction_l2, direction_linf)`` where:

        - ``raw_norms``: L2 norm of the raw gradient estimate, shape ``(N, 1)``.
        - ``direction_l2``: Unit-normalised gradient direction in L2, shape ``(N, C, H, W)``.
        - ``direction_linf``: Sign of the raw gradient (L∞ update direction), shape ``(N, C, H, W)``.
    """

    device = x_boundary.device
    dtype = x_boundary.dtype
    N = x_boundary.shape[0]  # batch size
    feature_shape = x_boundary.shape[1:]  # (C, H, W) if images
    d = x_boundary[0].numel()

    dist_n = lp_distance(x_boundary, x_orig, norm, batched=True).to(dtype)  # type: ignore

    if delta is not None:
        delta_n = torch.full((N,), float(delta), dtype=dtype, device=device)
    elif norm in ["l2", 2, "linf", np.inf]:
        delta_n = gamma * dist_n / d # adapted from Eq 15

    # Sample `num_evals' unit vectors per sample (B samples)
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

    decisions_list = []
    
    for chunk_start in range(0, N * num_evals, max_batch_size):
        chunk = X_batch[chunk_start : chunk_start + max_batch_size]
        decisions_list.append(phi(chunk))
        
    decisions = torch.cat(decisions_list)
    decisions = decisions.float().reshape(N, num_evals)


    if use_baseline:
        phi_tilde = decisions.mean(dim=1, keepdim=True)
        weights = decisions - phi_tilde
        raw_flat = (weights.unsqueeze(-1) * U).sum(dim=1) / (num_evals - 1)
    else:
        raw_flat = (decisions.unsqueeze(-1) * U).sum(dim=1) / num_evals

    raw = raw_flat.reshape(N, *feature_shape)

    raw_norms = torch.linalg.norm(raw_flat, dim=1, keepdim=True)
    safe_norms = raw_norms.clamp(min=1e-12)

    direction_l2 = (raw_flat / safe_norms).reshape(N, *feature_shape)

    direction_linf = torch.sign(raw)
    return (raw_norms, direction_l2, direction_linf)
