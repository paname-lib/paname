# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Utility functions for the diffusion_carlini attack from https://arxiv.org/abs/2301.13188"""

import numpy as np
import torch


def normalized_l2_distance(x1, x2, keepdim=True):
    """Compute the normalized L2 distance between two vectors.

    Parameters
    ----------
    x1 :
        torch.Tensor or numpy.ndarray with normalized values in [0, 1] of shape (C, H, W) or (B1, C, H, W) if bathched.
    x2 :
        torch.Tensor or numpy.ndarray with normalized values in [0, 1] of shape (C, H, W) or (B2, C, H, W) if bathched.

    Returns
    -------
    A scalar (torch.Tensor or numpy.floating) representing the normalized L2 distance between x1 and x2.
    If the inputs are  not batched.

    A 1D tensor or array of shape (B1,) or (B2,) if one of the inputs is batched.

    A matrix of shape (B1, B2) if both inputs are batched, where the entry (i, j)
    corresponds to the distance between x1[i] and x2[j].
    """

    if type(x1) is not type(x2):
        raise TypeError(f"both inputs must be the same type, got " f"{type(x1).__name__} and {type(x2).__name__}")
    if not keepdim:
        if x1.shape != x2.shape:
            raise ValueError(
                f"shape mismatch. expected input 1 of shape {x1.shape}"
                "to be equal to input 2 of shape {x2.shape} when  keepdim=False"
            )
    elif x1.shape[-3:] != x2.shape[-3:]:
        raise ValueError(f"shape mismatch. input 1 of shape {x1.shape[-3:]} vs input 2 of shape {x2.shape[-3:]}")

    # Sanity check that inputs are in [0, 1]
    lo = min(x1.min(), x2.min())
    hi = max(x1.max(), x2.max())
    if not (0 <= lo and hi <= 1):
        bad_input = "x1" if (x1.min() < 0 or x1.max() > 1) else "x2"
        raise ValueError(f"{bad_input} outside [0, 1]: min={lo}, max={hi}")

    if isinstance(x1, torch.Tensor):

        if keepdim and x1.dim() == 4 and x2.dim() == 4:
            # Compute pairwise distances between batches
            diff = x1.unsqueeze(1) - x2.unsqueeze(0)

        else:
            diff = (x1 - x2).float()

        return diff.pow(2).mean(dim=(-3, -2, -1)).sqrt()

    if isinstance(x1, np.ndarray):
        if keepdim and x1.ndim == 4 and x2.ndim == 4:
            # Compute pairwise distances between batches
            diff = x1[:, np.newaxis] - x2[np.newaxis, :]
        else:
            diff = x1.astype(np.float32) - x2.astype(np.float32)
        return np.sqrt((diff**2).mean(axis=(-3, -2, -1)))

    raise TypeError(f"unsupported type: {type(x1).__name__}")
