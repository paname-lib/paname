# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Utility functions for the diffusion_carlini attack from https://arxiv.org/abs/2301.13188"""

import numpy as np
import torch


def normalized_l2_distance(x1, x2):
    """Compute the normalized L2 distance between two vectors.

    Parameters
    ----------
    x1 :
        torch.Tensor or numpy.ndarray with normalized values in [0, 1] of shape (C, H, W) or (B, C, H, W) if bathched.
    x2 :
        torch.Tensor or numpy.ndarray with normalized values in [0, 1] of shape (C, H, W) or (B, C, H, W) if bathched.
    """
    if type(x1) is not type(x2):
        raise TypeError(f"both inputs must be the same type, got " f"{type(x1).__name__} and {type(x2).__name__}")

    if x1.shape != x2.shape:
        raise ValueError(f"shape mismatch. input 1 of shape {x1.shape} vs input 2 of shape {x2.shape}")

    # Sanity check that inputs are in [0, 1]
    lo = min(x1.min(), x2.min())
    hi = max(x1.max(), x2.max())
    if not (0 <= lo and hi <= 1):
        bad_input = "x1" if (x1.min() < 0 or x1.max() > 1) else "x2"
        raise ValueError(f"{bad_input} outside [0, 1]: min={lo}, max={hi}")

    if isinstance(x1, torch.Tensor):
        diff = (x1 - x2).float()
        if diff.dim() == 4:
            return diff.pow(2).mean(dim=(1, 2, 3)).sqrt()
        return diff.pow(2).mean().sqrt()

    if isinstance(x1, np.ndarray):
        diff = x1.astype(np.float32) - x2.astype(np.float32)
        if diff.ndim == 4:
            return np.sqrt((diff**2).mean(axis=(1, 2, 3)))
        return np.float32(np.sqrt((diff**2).mean()))

    raise TypeError(f"unsupported type: {type(x1).__name__}")
