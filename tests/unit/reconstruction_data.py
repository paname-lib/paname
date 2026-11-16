# SPDX-FileCopyrightText: 2026 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Shared synthetic text and image data for reconstruction metrics and report tests.

Text scenario (Hamming distance, threshold 1), targets T0..T3 and candidates C0..C4:

- T0 "abcd" (k=p), T1 "abce" (k=p), T2 "wxyz" (k=q), T3 "mnop" (k=q);
- C0 "abcd" (k=p, score 4): matches T0 (0) and T1 (1);
- C1 "wxyq" (k=q, score 3): matches T2 (1);
- C2 "abcf" (k=q, score 2): fails against the q targets (4), but matches T0 (1) of another k;
- C3 "zzzz" (k=p, score 1): fails (4);
- C4 "mnoo" (k=q, score -inf): filtered out, although it would match T3 (1).
"""

from typing import Any, cast

import datasets
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

from paname.extraction_techniques.reconstruction.utils import normalized_l2_distance
from paname.io.dataset import DataloaderBuilder, PanameDataset
from paname.metrics.reconstruction import ReconstructionResult


TEXT_TARGETS = ["abcd", "abce", "wxyz", "mnop"]
TEXT_TARGET_K = ["p", "p", "q", "q"]
TEXT_CANDIDATES = ["abcd", "wxyq", "abcf", "zzzz", "mnoo"]
TEXT_CANDIDATE_K = ["p", "q", "q", "p", "q"]
TEXT_SCORES = [4.0, 3.0, 2.0, 1.0, -np.inf]
TEXT_THRESHOLD = 1.0

# Image scenario (normalized L2 distance between constant gray images, i.e. |level1 - level2| / 255)
IMAGE_TARGET_LEVELS = [0, 100, 200]
IMAGE_CANDIDATE_LEVELS = [10, 150, 255, 105]
IMAGE_SCORES = [0.9, 0.5, 0.1, 0.3]
IMAGE_THRESHOLD = 0.1
IMAGE_SIZE = 8


def text_dataset(texts: list[str], k: list[str] | None = None) -> PanameDataset:
    """Builds a text dataset, with a ``k`` column if given."""

    columns: dict[str, Any] = {"text": texts, "membership": [0] * len(texts)}
    if k is not None:
        columns["k"] = k
    return PanameDataset(datasets.Dataset.from_dict(columns))


def make_text_dataloader_builder(batch_size: int = 2, **kwargs) -> DataloaderBuilder:
    """Dataloader builder yielding batches of texts; extra arguments are passed to the DataLoader."""

    def build(dataset: PanameDataset) -> DataLoader:
        return DataLoader(
            dataset.ds,  # type: ignore
            batch_size=batch_size,
            collate_fn=lambda batch: {"text": [item["text"] for item in batch]},
            **kwargs,
        )

    return build


# Deterministic dataloader yielding batches of 2 texts
text_dataloader_builder = make_text_dataloader_builder()


def hamming_distance(batch1: dict[str, list[str]], batch2: dict[str, list[str]]) -> np.ndarray:
    """Number of differing characters between texts of equal lengths, shape (len(batch1), len(batch2))."""

    return np.array(
        [[sum(c1 != c2 for c1, c2 in zip(t1, t2, strict=True)) for t2 in batch2["text"]] for t1 in batch1["text"]],
        dtype=float,
    )


def gray_image(level: int) -> Image.Image:
    """Constant RGB image with the given gray level."""

    return Image.fromarray(np.full((IMAGE_SIZE, IMAGE_SIZE, 3), level, dtype=np.uint8))


def image_dataset(levels: list[int], k: list[str] | None = None) -> PanameDataset:
    """Builds a dataset of constant gray PIL images, with a ``k`` column if given."""

    features = {
        "image": datasets.Image(),
        "membership": datasets.Value("int64"),
    }
    columns: dict[str, Any] = {"image": [gray_image(level) for level in levels], "membership": [0] * len(levels)}
    if k is not None:
        features["k"] = datasets.Value("string")
        columns["k"] = k
    return PanameDataset(datasets.Dataset.from_dict(columns, features=datasets.Features(features)))


def image_dataloader_builder(dataset: PanameDataset) -> DataLoader:
    """Deterministic dataloader yielding batches of 2 images as (B, C, H, W) float tensors in [0, 1]."""

    def collate(batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        images = np.stack([np.asarray(item["image"], dtype=np.float32) / 255.0 for item in batch])
        return {"image": torch.from_numpy(images).permute(0, 3, 1, 2)}

    return DataLoader(dataset.ds, batch_size=2, shuffle=False, collate_fn=collate)  # type: ignore


def image_distance(batch1: dict[str, torch.Tensor], batch2: dict[str, torch.Tensor]) -> torch.Tensor:
    """Normalized L2 distance between batches of images, computed on CPU."""

    return cast(torch.Tensor, normalized_l2_distance(batch1["image"], batch2["image"], device="cpu"))


def make_text_result(targeted: bool = True, **kwargs) -> ReconstructionResult:
    """ReconstructionResult on the text scenario; extra arguments are passed to ReconstructionResult."""

    return ReconstructionResult(
        ground_truth_dataset=text_dataset(TEXT_TARGETS, TEXT_TARGET_K if targeted else None),
        reconstructed_dataset=text_dataset(TEXT_CANDIDATES, TEXT_CANDIDATE_K if targeted else None),
        dataloader_builder=text_dataloader_builder,
        distance_fn=hamming_distance,
        threshold=TEXT_THRESHOLD,
        scores=TEXT_SCORES,
        **kwargs,
    )


def make_image_result(targeted: bool = False, **kwargs) -> ReconstructionResult:
    """ReconstructionResult on constant gray images, with a torch distance function; k is "dark" (level 0 target)
    or "light" (levels 100 and 200 targets) if targeted. Extra arguments are passed to ReconstructionResult."""

    target_k = ["dark", "light", "light"] if targeted else None
    candidate_k = ["dark", "light", "light", "dark"] if targeted else None
    return ReconstructionResult(
        ground_truth_dataset=image_dataset(IMAGE_TARGET_LEVELS, target_k),
        reconstructed_dataset=image_dataset(IMAGE_CANDIDATE_LEVELS, candidate_k),
        dataloader_builder=image_dataloader_builder,
        distance_fn=image_distance,
        threshold=IMAGE_THRESHOLD,
        scores=IMAGE_SCORES,
        **kwargs,
    )
