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
    max_batch_size: int = 256,
    seed: Optional[int] = None,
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
        max_batch_size: default 256, enables batching the evaluation to prevent GPU OOM.
        seed: Optional seed for the random directions. When ``None`` (default), a
            random seed is drawn automatically.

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
        delta_n = gamma * dist_n / d  # adapted from Eq 15

    # Sample `num_evals' unit vectors per sample (N*num_evals total), chunked so that
    # neither the full direction tensor `U` nor the full perturbed-input tensor `X`
    # is ever materialized at once.
    total = N * num_evals
    x_flat = x_boundary.reshape(N, d)

    # control randomness independently of the global random state
    base_seed = seed if seed is not None else torch.Generator(device=device).seed()
    gen = torch.Generator(device=device)

    # Pass 1: query phi chunk by chunk, keeping only the decisions tensor.
    decisions_list = []
    for chunk_start in range(0, total, max_batch_size):
        chunk_end = min(chunk_start + max_batch_size, total)

        gen.manual_seed(base_seed + chunk_start)
        u_chunk = torch.randn(chunk_end - chunk_start, d, device=device, dtype=dtype, generator=gen)
        u_chunk = u_chunk / (torch.linalg.norm(u_chunk, dim=1, keepdim=True) + 1e-12)

        sample_idx = torch.arange(chunk_start, chunk_end, device=device) // num_evals
        x_chunk = x_flat[sample_idx]
        delta_chunk = delta_n[sample_idx].reshape(-1, 1)  # type: ignore

        x_perturbed = (x_chunk + delta_chunk * u_chunk).reshape(-1, *feature_shape)
        if clip_min is not None or clip_max is not None:
            x_perturbed = torch.clamp(x_perturbed, clip_min, clip_max)

        decisions_list.append(phi(x_perturbed))

    decisions = torch.cat(decisions_list).float().reshape(N, num_evals)

    if use_baseline:
        phi_tilde = decisions.mean(dim=1, keepdim=True)
        weights = decisions - phi_tilde
    else:
        weights = decisions
    weights_flat = weights.reshape(total)

    raw_flat = torch.zeros(N, d, device=device, dtype=dtype)
    for chunk_start in range(0, total, max_batch_size):
        chunk_end = min(chunk_start + max_batch_size, total)

        gen.manual_seed(base_seed + chunk_start)  # generate same U vectors as previous loop
        u_chunk = torch.randn(chunk_end - chunk_start, d, device=device, dtype=dtype, generator=gen)
        u_chunk = u_chunk / (torch.linalg.norm(u_chunk, dim=1, keepdim=True) + 1e-12)

        sample_idx = torch.arange(chunk_start, chunk_end, device=device) // num_evals
        w_chunk = weights_flat[chunk_start:chunk_end].unsqueeze(-1)
        raw_flat.index_add_(0, sample_idx, w_chunk * u_chunk)

    raw_flat = raw_flat / (num_evals - 1 if use_baseline else num_evals)

    raw = raw_flat.reshape(N, *feature_shape)

    raw_norms = torch.linalg.norm(raw_flat, dim=1, keepdim=True)
    safe_norms = raw_norms.clamp(min=1e-12)

    direction_l2 = (raw_flat / safe_norms).reshape(N, *feature_shape)

    direction_linf = torch.sign(raw)
    return (raw_norms, direction_l2, direction_linf)
