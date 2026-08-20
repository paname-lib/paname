# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Utility functions for the diffusion_carlini attack from https://arxiv.org/abs/2301.13188"""

# pyright: reportPrivateImportUsage=false

import contextlib
from collections import defaultdict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import lru_cache
from typing import Optional, Union

import clip
import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial.distance import cdist as sc_cdist
from torch.functional import cdist as torch_cdist
from torchvision.transforms import Compose


BatchT = Union[torch.Tensor, np.ndarray]
DeviceT = Union[str, torch.device]


@lru_cache
def _load_clip_model(model, device):
    return clip.load(model, device=device)


def _resolve_device(device: DeviceT) -> torch.device:
    """Resolve a device argument into a torch.device, turning "auto" into cuda or cpu."""
    if isinstance(device, torch.device):
        return device
    if device == "auto":
        return torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    return torch.device(device)


def _check_inputs(x1: BatchT, x2: BatchT) -> tuple[BatchT, BatchT]:
    """Validate and normalize a pair of image batches before a distance/similarity computation.

    Ensures x1 and x2 are the same type (both torch.Tensor or both numpy.ndarray), adds a batch
    dimension if either input is unbatched (ndim == 3), checks that their shapes match and checks
    that all values lie in [0, 1].

    Parameters
    ----------
    x1 :
        torch.Tensor or numpy.ndarray with normalized values in [0, 1] of shape (C, H, W) or (B1, C, H, W).
    x2 :
        torch.Tensor or numpy.ndarray with normalized values in [0, 1] of shape (C, H, W) or (B2, C, H, W).
    Returns
    -------
    The (x1, x2) pair, batched if needed.
    Raises
    ------
    TypeError
        If x1 and x2 are not the same type.
    ValueError
        If x1 and x2 have mismatched (C, H, W) shapes, or if either contains values outside [0, 1].
    """
    if type(x1) is not type(x2):
        raise TypeError(f"both inputs must be the same type, got " f"{type(x1).__name__} and {type(x2).__name__}")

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

    # Sanity check that inputs are in [0, 1]
    x1_min, x1_max = x1.min(), x1.max()
    x2_min, x2_max = x2.min(), x2.max()
    lo, hi = min(x1_min, x2_min), max(x1_max, x2_max)
    if not (0 <= lo and hi <= 1):
        bad_input = "x1" if (x1_min < 0 or x1_max > 1) else "x2"
        raise ValueError(f"{bad_input} outside [0, 1]: min={lo}, max={hi}")

    return x1, x2


def clip_feature_cosine_similarity(
    x1: BatchT,
    x2: BatchT,
    device: DeviceT = "auto",
    _model: Optional[torch.nn.Module] = None,
    _preprocess: Optional[Compose] = None,
) -> BatchT:
    """Compute the cosine similarity between the features extracted from x1 and x2 using a CLIP model.

    Parameters
    ----------
    x1 :
        torch.Tensor or numpy.ndarray with normalized values in [0, 1] of shape (C, H, W) or (B1, C, H, W) if batched.
        Resized to (224, 224) internally before being fed to the CLIP model.
    x2 :
        torch.Tensor or numpy.ndarray with normalized values in [0, 1] of shape (C, H, W) or (B2, C, H, W) if batched.
        Resized to (224, 224) internally before being fed to the CLIP model.
    device : str, optional
        The device to use for the CLIP model. If "auto", it will use "cuda" if available, otherwise "cpu".
    _model, _preprocess : optional
        Pre-loaded CLIP model and preprocess pipeline. When provided, skips the clip.load() call.
    Returns
    -------
    A matrix of shape (B1, B2) if both inputs are batched, where the entry (i, j)
    corresponds to the cosine similarity between x1[i] and x2[j].
    """
    x1, x2 = _check_inputs(x1, x2)

    _device = _resolve_device(device)
    if _model is None or _preprocess is None:
        _model, _preprocess = _load_clip_model("ViT-B/32", _device)
    clip_normalize = _preprocess.transforms[-1]  # just the normalization step
    with torch.no_grad():
        t1 = torch.Tensor(x1).to(_device) if isinstance(x1, np.ndarray) else x1.to(_device)
        t2 = torch.Tensor(x2).to(_device) if isinstance(x2, np.ndarray) else x2.to(_device)

        n1 = t1.shape[0]
        t = torch.cat([t1, t2], dim=0).float()
        t = F.interpolate(t, size=(224, 224), mode="bicubic", align_corners=False)
        t = clip_normalize(t)

        f = _model.encode_image(t)  # type: ignore
        f1, f2 = f[:n1], f[n1:]

        # Normalize the features to unit length
        f1_norm = f1 / f1.norm(dim=-1, keepdim=True)
        f2_norm = f2 / f2.norm(dim=-1, keepdim=True)

        # Compute cosine similarity using matrix multiplication
        return (f1_norm @ f2_norm.T).cpu().numpy() if isinstance(x1, np.ndarray) else (f1_norm @ f2_norm.T)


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
        return torch_cdist(x1.reshape(N, d).float(), x2.reshape(M, d).float(), p=2) / (d**0.5)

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
    early_exiting_threshold: Optional[float] = None,
    parallel: bool = False,
    device: DeviceT = "auto",
) -> BatchT:
    """Compute the intra-clique L2 distance between two vectors. Main idea is to split the image into non overlapping
    patches and compute the L2 distance between corresponding patches, then select the maximum distance.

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
            "parallel and early_exiting_threshold cannot be used together since early exiting relies on "
            "sequential processing of patches"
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
            # via torch_cdist instead (zero-copy from/to numpy on CPU) rather than looping per patch.
            x1_flat = x1_p.reshape(N, nh * nw, patch_dim).transpose(1, 0, 2)
            x2_flat = x2_p.reshape(M, nh * nw, patch_dim).transpose(1, 0, 2)

            t1_flat = torch.from_numpy(x1_flat)
            t2_flat = torch.from_numpy(x2_flat)
            max_dist = (torch_cdist(t1_flat, t2_flat).max(dim=0).values / (patch_dim**0.5)).numpy()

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
            max_dist = torch_cdist(x1_flat, x2_flat).max(dim=0).values / (patch_dim**0.5)
        else:
            max_dist = x1.new_zeros(N, M).float()
            for i in range(nh * nw):
                patch_dist = torch_cdist(x1_p[:, i].reshape(N, -1).float(), x2_p[:, i].reshape(M, -1).float(), p=2) / (
                    patch_dim**0.5
                )
                max_dist = max_dist.maximum(patch_dist)
                if early_exiting_threshold is not None and (max_dist > early_exiting_threshold).all():
                    break

    else:
        raise TypeError("patched_l2_distance only supports torch.Tensor or numpy.ndarray inputs")

    return max_dist


def find_near_duplicates(
    X1: BatchT,
    X2: Optional[BatchT] = None,
    batch_size: int = 128,
    threshold: float = 0.1,
    device: DeviceT = "auto",
    num_workers: int = 4,
    norm_fn: Callable = normalized_l2_distance,
    similarity_based: bool = False,
    **kwargs,
) -> list[tuple[int, int, float]]:
    """Find the closest vectors in a batch x using normalized L2 distance or cosine similarity.

    Parameters
    ----------
    X1 :
        torch.Tensor or numpy.ndarray with normalized values in [0, 1] of shape (C, H, W).
    X2 :
        torch.Tensor or numpy.ndarray with normalized values in [0, 1] of shape (C, H, W). If None,
        it will be set to X1, by default None.
    batch_size : int, optional
        The batch size to use for computing pairwise distances, by default 128.
    threshold : float, optional
        The threshold for considering a pair of vectors as near duplicates, by default 0.1.
    device : str, optional
        If "auto", it will use "cuda" if available, otherwise "cpu".
    num_workers : int
        Number of threads for parallel block processing. Defaults to 4.
        Set to 1 to disable parallelism explicitly.
    norm_fn : function, optional
        The function to use for computing distances or similarities between vectors.
        It should take two batches of vectors and return a matrix of pairwise distances or similarities.
        By default, it is set to normalized_l2_distance, but it can be overridden to use a custom distance
        function if needed (e.g., clip_feature_cosine_similarity for feature-based near duplicate detection).
        If norm_fn is a similarity function (like clip_feature_cosine_similarity), please ensure to
        set similarity_based=True.
    similarity_based : bool, optional
        Whether the norm_fn is a similarity function (like clip_feature_cosine_similarity) or a distance function.
        If True, pairs with similarity above the threshold will be considered near duplicates. If False, pairs
        with distance below the threshold will be considered near duplicates. By default False.
    **kwargs :
        Additional keyword arguments to pass to norm_fn. Includes patch_size and early_exiting_threshold for
        patched_l2_distance, and _model and _preprocess for clip_feature_cosine_similarity.
    Returns
    -------
    A list of tuples (i, j, distance) where i and j are the indices of the closest vectors in X1 and X2 respectively,
    and distance is their distance or similarity.
    """

    if X2 is None:
        X2 = X1
        self_compare = True
    else:
        self_compare = False
    _device = _resolve_device(device)
    on_gpu = isinstance(X1, torch.Tensor) and _device == torch.device("cuda")
    stream_pool = [torch.cuda.Stream() for _ in range(num_workers)] if on_gpu else None

    # Pre-load CLIP once to avoid reloading it per block
    clip_model, clip_preprocess = kwargs.get("_model"), kwargs.get("_preprocess")

    if norm_fn is clip_feature_cosine_similarity and (clip_model is None or clip_preprocess is None):
        clip_model, clip_preprocess = _load_clip_model("ViT-B/32", _device)
        kwargs.update({"_model": clip_model, "_preprocess": clip_preprocess})

    N, M = X1.shape[0], X2.shape[0]

    # Build the list of all block coordinates upfront
    block_coords = [
        (i0, min(i0 + batch_size, N), j0, min(j0 + batch_size, M))
        for i0 in range(0, N, batch_size)
        for j0 in range(i0 if self_compare else 0, M, batch_size)
    ]

    def process_block(i0, i1, j0, j1, worker_id=0):
        stream = stream_pool[worker_id % num_workers] if stream_pool is not None else None
        ctx = torch.cuda.stream(stream) if stream is not None else contextlib.nullcontext()
        with ctx:
            block = norm_fn(X1[i0:i1], X2[j0:j1], device=_device, **kwargs)

        if isinstance(block, torch.Tensor):
            mask = block > threshold if similarity_based else block < threshold
            hits = mask.nonzero(as_tuple=True)  # idx of non zero elements

            if self_compare:
                keep = (hits[0] + i0) < (hits[1] + j0)
                hits = (hits[0][keep], hits[1][keep])

            if hits[0].numel() == 0:
                return None

            values = block[hits]
            if stream is not None:
                stream.synchronize()
            local_i = hits[0].cpu().numpy()
            local_j = hits[1].cpu().numpy()
            values = values.cpu().numpy()
            return local_i + i0, local_j + j0, values

        if stream is not None:
            stream.synchronize()

        local_i, local_j = np.where(block < threshold) if not similarity_based else np.where(block > threshold)

        if local_i.size == 0:
            return None

        global_i = local_i + i0
        global_j = local_j + j0

        if self_compare:
            mask = global_i < global_j
            local_i, local_j = local_i[mask], local_j[mask]
            global_i, global_j = global_i[mask], global_j[mask]
            if local_i.size == 0:
                return None

        return global_i, global_j, block[local_i, local_j]

    chunks_i, chunks_j, chunks_d = [], [], []

    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        futures = {
            executor.submit(process_block, *coords, worker_id=i % num_workers): coords
            for i, coords in enumerate(block_coords)
        }
        for future in as_completed(futures):
            result = future.result()
            if result is not None:
                gi, gj, d = result
                chunks_i.append(gi)
                chunks_j.append(gj)
                chunks_d.append(d)

    idx_i = np.concatenate(chunks_i) if chunks_i else np.empty(0, dtype=np.int64)
    idx_j = np.concatenate(chunks_j) if chunks_j else np.empty(0, dtype=np.int64)
    dists = np.concatenate(chunks_d) if chunks_d else np.empty(0, dtype=np.float32)

    order = np.argsort(dists) if not similarity_based else np.argsort(-dists)
    idx_i, idx_j, dists = idx_i[order], idx_j[order], dists[order]

    return list(zip(idx_i.tolist(), idx_j.tolist(), dists.tolist()))


def group_near_duplicates(pairs: list[tuple[int, int, float]]) -> dict[int, list[int]]:
    """Group indices from `find_near_duplicates` pairs into a per-index neighbor cluster.

    If indices 1-2 and 1-3 are both reported as near-duplicate pairs, this returns
    {1: [2, 3], 2: [1], 3: [1]}, i.e. each index is mapped to the other indices it
    was directly matched against.

    Parameters
    ----------
    pairs :
        Output of find_near_duplicates: a list of (i, j, distance_or_similarity) tuples.

    Returns
    -------
    A dict mapping each index to the list of indices it was found near-duplicate with.
    Indices that never appear in `pairs` are not included.
    """
    neighbors: dict[int, list[int]] = defaultdict(list)
    for i, j, _ in pairs:
        neighbors[i].append(j)
        neighbors[j].append(i)

    return dict(neighbors)


# TODO: optimize np.where by filtering and moving only results below threshold to CPU
# TODO: add multi-GPU support by assigning different blocks to different devices and moving only results to CPU
