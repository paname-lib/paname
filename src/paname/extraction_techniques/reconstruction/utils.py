# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Utility functions for the diffusion_carlini attack from https://arxiv.org/abs/2301.13188"""

from functools import lru_cache
from typing import cast

import numpy as np
import torch
from scipy.spatial.distance import cdist as sc_cdist
from transformers import CLIPModel, CLIPProcessor
from tqdm.auto import tqdm

from paname.config import DIV_EPSILON


BatchT = torch.Tensor | np.ndarray
DeviceT = str | torch.device


@lru_cache
def _load_clip_model(device: torch.device):
    """Loads a clip model and its processor on the given device and caches them, one entry per device"""
    model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
    model.to(device)  # pyright: ignore[reportArgumentType]
    processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    return processor, model


def _extract_embedding(batch: BatchT, do_rescale: bool = True, device: DeviceT = "auto", batch_size: int = 64):
    
    # Resolve before the cached call so that e.g. "auto" and "cuda" share the same cached model
    _processor, _model = _load_clip_model(_resolve_device(device))

    # Embed by chunks of batch_size images so large image sets do not run out of memory
    embs = []
    for start in tqdm(range(0, len(batch), batch_size), desc="embedding"):
        chunk = batch[start : start + batch_size]
        inputs = _processor.image_processor(chunk, return_tensors="pt", do_rescale=do_rescale).to(_model.device)

        with torch.no_grad():
            out = _model.get_image_features(**inputs)
            # transformers>=5 seems to return a BaseModelOutputWithPooling, older versions return the tensor directly
            embs.append(cast(torch.Tensor, getattr(out, "pooler_output", out)))
    embs = torch.cat(embs)
    assert embs.shape[-1] == 512, f"expected 512-dim CLIP embeddings, got {embs.shape[-1]}"
    return torch.nn.functional.normalize(embs, dim=-1, eps=DIV_EPSILON)


def cosine_similarity(
    input1: BatchT, input2: BatchT | None = None, do_rescale: bool = True,
    device: DeviceT = "auto", batch_size: int = 64
):
    """Extracts CLIP embedding features of two image sets then compute cosine similarity between them.

    Parameters
    ----------
    input1 :
        torch.Tensor or numpy.ndarray of shape (C, H, W) or (B1, C, H, W) if batched,
        with values in [0, 255] if do_rescale is True, in [0, 1] otherwise.
    input2 : optional
        torch.Tensor or numpy.ndarray of shape (C, H, W) or (B2, C, H, W) if batched, same value range as input1.
        If None, the similarity of input1 with itself is computed.
    do_rescale : bool, optional
        Leave to True (default) if pixel values are in [0, 255] so they are rescaled to [0, 1] before CLIP.
        Set to False if they are already in [0, 1]. With do_rescale=True, floating point inputs whose values are
        all in [0, 1] raise a ValueError, since they are most likely already normalized.
    device : str, optional
        The device on which the CLIP model runs. If "auto", it will use "cuda" if available, otherwise "cpu".
        torch.Tensor results are returned on this device.
    batch_size : int, optional
        The number of images embedded by CLIP at once, by default 64. Lower it if CLIP runs out of memory.
    Returns
    -------
    A matrix of shape (B1, B2), where the entry (i, j) is the cosine similarity between input1[i] and input2[j].
    """
    if batch_size < 1:
        raise ValueError(f"batch_size must be a positive integer, got {batch_size}")
    is_self = input2 is None
    # Read dtypes before _check_inputs, which casts unbatched numpy inputs to float32
    is_float = [_is_floating(x) for x in (input1, input2) if x is not None]
    input1, input2 = _check_inputs(input1, input1 if input2 is None else input2, max_value=255.0 if do_rescale else 1.0)

    # Float images already in [0, 1] also pass the [0, 255] range check, but CLIP would divide them by 255 again.
    # Integer images are skipped: they cannot hold normalized values, a max <= 1 just means a (near) black image.
    if do_rescale:
        for name, x, x_is_float in zip(("input1", "input2"), (input1, input2), is_float, strict=False):
            if x_is_float and float(x.max()) <= 1:
                raise ValueError(
                    f"{name} looks already normalized to [0, 1] (max={float(x.max())}) but do_rescale=True would "
                    "divide it by 255 again. Pass do_rescale=False for [0, 1] images."
                )

    emb1_norm = _extract_embedding(input1, do_rescale=do_rescale, device=device, batch_size=batch_size)
    emb2_norm = (
        emb1_norm
        if is_self
        else _extract_embedding(input2, do_rescale=do_rescale, device=device, batch_size=batch_size)
    )
    return (emb1_norm @ emb2_norm.T).cpu().numpy() if isinstance(input1, np.ndarray) else (emb1_norm @ emb2_norm.T)


def _is_floating(x: BatchT) -> bool:
    """Return whether a torch.Tensor or numpy.ndarray has a floating point dtype."""
    if isinstance(x, torch.Tensor):
        return x.is_floating_point()
    return bool(np.issubdtype(x.dtype, np.floating))


def _resolve_device(device: DeviceT) -> torch.device:
    """Resolve a device argument into a torch.device, turning "auto" into cuda or cpu."""
    if isinstance(device, torch.device):
        return device
    if device == "auto":
        return torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    return torch.device(device)


def _check_inputs(x1: BatchT, x2: BatchT, max_value: float = 1.0) -> tuple[BatchT, BatchT]:
    """Validate and normalize a pair of image batches before a distance/similarity computation.

    Ensures x1 and x2 are the same type (both torch.Tensor or both numpy.ndarray), adds a batch
    dimension if either input is unbatched (ndim == 3), checks that their shapes match and checks
    that all values lie in [0, max_value].

    Parameters
    ----------
    x1 :
        torch.Tensor or numpy.ndarray with values in [0, max_value] of shape (C, H, W) or (B1, C, H, W).
    x2 :
        torch.Tensor or numpy.ndarray with values in [0, max_value] of shape (C, H, W) or (B2, C, H, W).
    max_value : float, optional
        Upper bound of the allowed value range, by default 1.0 (normalized images).
    Returns
    -------
    The (x1, x2) pair, batched if needed.
    Raises
    ------
    TypeError
        If x1 and x2 are not the same type.
    ValueError
        If x1 and x2 have mismatched (C, H, W) shapes, or if either contains values outside [0, max_value].
    """
    if type(x1) is not type(x2):
        raise TypeError(f"both inputs must be the same type, got {type(x1).__name__} and {type(x2).__name__}")

    if x1.ndim == 3:
        if isinstance(x1, torch.Tensor):
            x1 = x1.unsqueeze(0)
        else:
            x1 = x1.reshape(-1, *x1.shape).astype(np.float32, copy=False)

    if x2.ndim == 3:
        if isinstance(x2, torch.Tensor):
            x2 = x2.unsqueeze(0)
        else:
            x2 = x2.reshape(-1, *x2.shape).astype(np.float32, copy=False)

    if x1.shape[-3:] != x2.shape[-3:]:
        raise ValueError(f"shape mismatch. input 1 of shape {x1.shape[-3:]} vs input 2 of shape {x2.shape[-3:]}")

    # Sanity check that inputs are in [0, max_value]; each input is checked independently so the
    # error names every offending input (and NaN values fail the check instead of vanishing).
    x1_min, x1_max = float(x1.min()), float(x1.max())
    x2_min, x2_max = float(x2.min()), float(x2.max())
    violators = []
    if not (x1_min >= 0 and x1_max <= max_value):
        violators.append(f"x1 (min={x1_min}, max={x1_max})")
    if not (x2_min >= 0 and x2_max <= max_value):
        violators.append(f"x2 (min={x2_min}, max={x2_max})")
    if violators:
        raise ValueError(f"{' and '.join(violators)} outside [0, {max_value:g}]")

    return x1, x2


def normalized_l2_distance(x1: BatchT, x2: BatchT, device: DeviceT = "auto") -> BatchT:
    """Compute the normalized L2 distance between two vectors.

    Parameters
    ----------
    x1 :
        torch.Tensor or numpy.ndarray with normalized values in [0, 1] of shape (C, H, W) or (B1, C, H, W) if batched.
    x2 :
        torch.Tensor or numpy.ndarray with normalized values in [0, 1] of shape (C, H, W) or (B2, C, H, W) if batched.
    device : str, optional
        The device to use for computation if inputs are torch.Tensor.
        If "auto", it will use "cuda" if available, otherwise "cpu". Only relevant if inputs are torch.Tensor.
    Returns
    -------
    A matrix of shape (B1, B2) if both inputs are batched, where the entry (i, j)
    corresponds to the distance between x1[i] and x2[j].
    """

    x1, x2 = _check_inputs(x1, x2)

    d = int(np.prod(x1.shape[-3:]))
    N = x1.shape[0]
    M = x2.shape[0]

    if isinstance(x1, torch.Tensor) and isinstance(x2, torch.Tensor):
        # Use torch.cdist to compute pairwise distances between batches for efficiency
        _device = _resolve_device(device)
        x1 = x1.to(_device)
        x2 = x2.to(_device)
        return torch.cdist(x1.reshape(N, d).float(), x2.reshape(M, d).float(), p=2) / (d**0.5)

    if isinstance(x1, np.ndarray) and isinstance(x2, np.ndarray):
        return sc_cdist(
            x1.reshape(N, -1).astype(np.float32, copy=False),
            x2.reshape(M, -1).astype(np.float32, copy=False),
            metric="euclidean",
        ) / np.sqrt(d)

    raise TypeError(f"unsupported type: {type(x1).__name__}")


def patched_l2_distance(
    x1: BatchT,
    x2: BatchT,
    patch_size: int = 128,
    early_exiting_threshold: float | None = None,
    parallel: bool = False,
    device: DeviceT = "auto",
) -> BatchT:
    """Compute the intra-clique L2 distance between two vectors. Main idea is to split the image into non overlapping
    patches and compute the L2 distance between corresponding patches, then select the maximum distance.

    .. warning::
        `parallel` and `early_exiting_threshold` cannot be combined: passing both raises a ``ValueError``,
        because early exiting requires the sequential patch processing that the parallel path does not support.

    Parameters
    ----------
    x1 :
        torch.Tensor or numpy.ndarray with normalized values in [0, 1] of shape (C, H, W) or (B1, C, H, W) if batched.
    x2 :
        torch.Tensor or numpy.ndarray with normalized values in [0, 1] of shape (C, H, W) or (B2, C, H, W) if batched.
    patch_size : int, optional
        The size of the patches to split the image into, by default 128.
        # TODO: should we enable tuples for non-square patches?
    early_exiting_threshold : float, optional
        If provided, the function will return early if it finds a patch distance above this threshold, by default None.
    parallel : bool, optional
        Whether to compute patch distances in parallel. If True, the function will use batch processing
        to compute distances for all patches at once, which can be faster on GPU but may consume more memory.
        If False, the function will compute distances sequentially for each patch, which can be more memory
        efficient but slower, by default False.
        Note the sequential path is only worthwhile in combination with `early_exiting_threshold`:
        without a threshold, `parallel=False` is silently coerced to the parallel path.
    device : str, optional
        The device to use for computation if inputs are torch.Tensor.
        If "auto", it will use "cuda" if available, otherwise "cpu". Only relevant if inputs are torch.Tensor.
    Returns
    -------
    A matrix of shape (B1, B2) if both inputs are batched, where the entry (i, j)
    corresponds to the distance between x1[i] and x2[j].
    """
    if parallel and early_exiting_threshold is not None:
        raise ValueError(
            f"parallel={parallel} and early_exiting_threshold={early_exiting_threshold} cannot be used together: "
            "early exiting relies on the sequential patch processing that the parallel path does not support."
        )
    # Sequential processing is only worthwhile when it can early-exit; otherwise the
    # batched (parallel) path does the same work with less overhead.
    parallel = parallel or early_exiting_threshold is None

    x1, x2 = _check_inputs(x1, x2)

    N, C, H, W = x1.shape
    M = x2.shape[0]

    if H % patch_size or W % patch_size:
        raise ValueError(f"image dimensions {H}x{W} are not divisible by patch_size {patch_size}")

    nh, nw = H // patch_size, W // patch_size
    p = patch_size
    patch_dim = C * p * p

    if isinstance(x1, np.ndarray) and isinstance(x2, np.ndarray):
        x1_p = x1.reshape(N, C, nh, p, nw, p).transpose(0, 2, 4, 1, 3, 5).reshape(N, nh * nw, C, p, p)
        x2_p = x2.reshape(M, C, nh, p, nw, p).transpose(0, 2, 4, 1, 3, 5).reshape(M, nh * nw, C, p, p)
        if parallel:
            # scipy's cdist only supports 2D inputs, so batched per-patch distances are computed
            # via torch.cdist instead (zero-copy from/to numpy on CPU) rather than looping per patch.
            x1_flat = x1_p.reshape(N, nh * nw, patch_dim).transpose(1, 0, 2)
            x2_flat = x2_p.reshape(M, nh * nw, patch_dim).transpose(1, 0, 2)

            # Coerce to float32 so 16-bit (or integer) inputs do not reach torch.cdist, which
            # only supports floating point; the sequential path already upcasts per patch.
            t1_flat = torch.from_numpy(x1_flat.astype(np.float32, copy=False))
            t2_flat = torch.from_numpy(x2_flat.astype(np.float32, copy=False))
            max_dist = (torch.cdist(t1_flat, t2_flat).max(dim=0).values / (patch_dim**0.5)).numpy()

        else:
            max_dist = np.zeros((N, M), dtype=np.float32)
            for i in range(nh * nw):
                patch_dist = sc_cdist(
                    x1_p[:, i].reshape(N, -1).astype(np.float32, copy=False),
                    x2_p[:, i].reshape(M, -1).astype(np.float32, copy=False),
                    metric="euclidean",
                ) / np.sqrt(patch_dim)
                max_dist = np.maximum(max_dist, patch_dist)
                if early_exiting_threshold is not None and (max_dist > early_exiting_threshold).all():
                    break

    elif isinstance(x1, torch.Tensor) and isinstance(x2, torch.Tensor):
        _device = _resolve_device(device)
        x1 = x1.to(_device)
        x2 = x2.to(_device)
        x1_p = x1.reshape(N, C, nh, p, nw, p).permute(0, 2, 4, 1, 3, 5).reshape(N, nh * nw, C, p, p)
        x2_p = x2.reshape(M, C, nh, p, nw, p).permute(0, 2, 4, 1, 3, 5).reshape(M, nh * nw, C, p, p)

        if parallel:
            # (n_patches, N, patch_dim) and (n_patches, M, patch_dim)
            x1_flat = x1_p.reshape(N, nh * nw, patch_dim).permute(1, 0, 2).float()
            x2_flat = x2_p.reshape(M, nh * nw, patch_dim).permute(1, 0, 2).float()
            max_dist = torch.cdist(x1_flat, x2_flat).max(dim=0).values / (patch_dim**0.5)
        else:
            max_dist = x1.new_zeros(N, M).float()
            for i in range(nh * nw):
                patch_dist = torch.cdist(x1_p[:, i].reshape(N, -1).float(), x2_p[:, i].reshape(M, -1).float(), p=2) / (
                    patch_dim**0.5
                )
                max_dist = max_dist.maximum(patch_dist)
                if early_exiting_threshold is not None and (max_dist > early_exiting_threshold).all():
                    break

    else:
        raise TypeError("patched_l2_distance only supports torch.Tensor or numpy.ndarray inputs")

    return max_dist
