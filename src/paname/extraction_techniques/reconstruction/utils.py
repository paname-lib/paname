# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Utility functions for the diffusion_carlini attack from https://arxiv.org/abs/2301.13188"""

import clip
import numpy as np
import torch
from scipy.spatial.distance import cdist as sc_cdist
from torch.functional import cdist as torch_cdist


def clip_feature_cosine_similarity(x1, x2, device="auto"):
    """Compute the cosine similarity between the features extracted from x1 and x2 using a CLIP model.

    Parameters
    ----------
    x1 :
        torch.Tensor or numpy.ndarray with normalized values in [0, 1] of shape (C, H, W) or (B1, C, H, W) if bathched.
    x2 :
        torch.Tensor or numpy.ndarray with normalized values in [0, 1] of shape (C, H, W) or (B2, C, H, W) if bathched.
    device : str, optional
        The device to use for the CLIP model. If "auto", it will use "cuda" if available, otherwise "cpu".
    Returns
    -------
    A scalar (torch.Tensor or numpy.floating) representing the cosine similarity between x1 and x2.
    If the inputs are not batched.
    A 1D tensor or array of shape (B1,) or (B2,) if one of the inputs is batched.
    A matrix of shape (B1, B2) if both inputs are batched, where the entry (i, j)
    corresponds to the cosine similarity between x1[i] and x2[j].
    """
    if type(x1) is not type(x2):
        raise TypeError(f"both inputs must be the same type, got " f"{type(x1).__name__} and {type(x2).__name__}")

    if x1.ndim == 3:
        if type(x1) is torch.Tensor:
            x1 = x1.unsqueeze(0)
        else:
            x1 = x1.reshape(-1, *x1.shape).astype(np.float32, copy=False)

    if x2.ndim == 3:
        if type(x2) is torch.Tensor:
            x2 = x2.unsqueeze(0)
        else:
            x2 = x2.reshape(-1, *x2.shape).astype(np.float32, copy=False)

    if x1.shape[-3:] != x2.shape[-3:]:
        raise ValueError(f"shape mismatch. input 1 of shape {x1.shape[-3:]} vs input 2 of shape {x2.shape[-3:]}")

    # Sanity check that inputs are in [0, 1]
    lo = min(x1.min(), x2.min())
    hi = max(x1.max(), x2.max())
    if not (0 <= lo and hi <= 1):
        bad_input = "x1" if (x1.min() < 0 or x1.max() > 1) else "x2"
        raise ValueError(f"{bad_input} outside [0, 1]: min={lo}, max={hi}")

    device = device if device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    model, preprocess = clip.load("ViT-B/32", device=device)
    clip_normalize = preprocess.transforms[-1]  # just the normalization step
    was_numpy = isinstance(x1, np.ndarray)
    with torch.no_grad():
        t1 = torch.Tensor(x1) if was_numpy else x1
        t2 = torch.Tensor(x2) if was_numpy else x2

        t1 = clip_normalize(t1.float())
        t2 = clip_normalize(t2.float())

        f1 = model.encode_image(t1).to(device)
        f2 = model.encode_image(t2).to(device)

        # Normalize the features to unit length
        f1_norm = f1 / f1.norm(dim=-1, keepdim=True)
        f2_norm = f2 / f2.norm(dim=-1, keepdim=True)

        # Compute cosine similarity using matrix multiplication
        return (f1_norm @ f2_norm.T).cpu().numpy() if was_numpy else (f1_norm @ f2_norm.T)


def normalized_l2_distance(x1, x2):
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
    If the inputs are  not batched or keepdim=False.

    A 1D tensor or array of shape (B1,) or (B2,) if one of the inputs is batched and keepdim=True.

    A matrix of shape (B1, B2) if both inputs are batched, where the entry (i, j)
    corresponds to the distance between x1[i] and x2[j] if keepdim=True.
    """

    if type(x1) is not type(x2):
        raise TypeError(f"both inputs must be the same type, got " f"{type(x1).__name__} and {type(x2).__name__}")

    if x1.ndim == 3:
        if type(x1) is torch.Tensor:
            x1 = x1.unsqueeze(0)
        else:
            x1 = x1.reshape(-1, *x1.shape).astype(np.float32, copy=False)

    if x2.ndim == 3:
        if type(x2) is torch.Tensor:
            x2 = x2.unsqueeze(0)
        else:
            x2 = x2.reshape(-1, *x2.shape).astype(np.float32, copy=False)

    if x1.shape[-3:] != x2.shape[-3:]:
        raise ValueError(f"shape mismatch. input 1 of shape {x1.shape[-3:]} vs input 2 of shape {x2.shape[-3:]}")

    # Sanity check that inputs are in [0, 1]
    lo = min(x1.min(), x2.min())
    hi = max(x1.max(), x2.max())
    if not (0 <= lo and hi <= 1):
        bad_input = "x1" if (x1.min() < 0 or x1.max() > 1) else "x2"
        raise ValueError(f"{bad_input} outside [0, 1]: min={lo}, max={hi}")

    d = int(np.prod(x1.shape[-3:]))
    N = x1.shape[0]
    M = x2.shape[0]

    if isinstance(x1, torch.Tensor):
        # Use torch.cdist to compute pairwise distances between batches for efficiency
        return torch_cdist(x1.reshape(N, d).float(), x2.reshape(M, d).float(), p=2) / (d**0.5)

    if isinstance(x1, np.ndarray) and isinstance(x2, np.ndarray):
        return sc_cdist(
            x1.reshape(N, -1).astype(np.float32, copy=False),
            x2.reshape(M, -1).astype(np.float32, copy=False),
            metric="euclidean",
        ) / np.sqrt(d)

    raise TypeError(f"unsupported type: {type(x1).__name__}")
