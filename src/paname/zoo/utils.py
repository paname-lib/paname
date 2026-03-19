# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

"""
Utilities for building auditing scenarios from datasets.

Also provides ``build_local_shadow_pool`` to train and serialise shadow models from a
zoo entry, producing a ready-to-use ``LocalModelShadowModelPool``.
"""

import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any, Optional, Sequence

import joblib
import numpy as np
from datasets import Dataset as ArrowDataset
from torch.utils.data import DataLoader

from paname.config import SHADOW_POOL_CACHE_DIR
from paname.extraction_techniques.mia.shadow_models.base import ResamplingDetails
from paname.extraction_techniques.mia.shadow_models.local_model import LocalModelShadowModelPool
from paname.io.dataset import MIADataset
from paname.utils.resampling import indices_to_mask, resampling_indices_strict_half


# --- MIADataset <-> numpy conversion utilities


def get_x_y_membership_from_sklearn_mia_dataset(mia_dataset: MIADataset) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Extract features, labels, and membership status from a scikit-learn compatible MIADataset.

    This utility unpacks the underlying arrays from an MIADataset formatted for tabular data.
    It specifically assumes the dataset contains the columns `"x"`, `"y"`, and `"membership"`.

    Parameters
    ----------
    mia_dataset : MIADataset
        The dataset containing the tabular data and membership information.

    Returns
    -------
    X : np.ndarray
        The feature matrix of the dataset.
    y : np.ndarray
        The target labels or continuous target values.
    membership : np.ndarray
        A boolean array indicating membership status for each sample
        (True for members, False for non-members).
    """

    ds = mia_dataset.huggingface_dataset.with_format("numpy")
    X = np.stack(ds["x"])
    y = np.stack(ds["y"])
    membership = np.stack(ds["membership"])
    return X, y, membership


def get_mia_dataset_from_x_y_membership(X: np.ndarray, y: np.ndarray, membership: Sequence[bool]) -> MIADataset:
    """
    Construct an MIADataset from scikit-learn style arrays and a membership sequence.

    This function creates an underlying Hugging Face Arrow dataset mapping the provided
    inputs to `"x"`, `"y"`, and `"membership"` columns, and wraps it in a Paname `MIADataset`.

    Parameters
    ----------
    X : np.ndarray
        The feature matrix.
    y : np.ndarray
        The target labels or continuous target values.
    membership : Sequence[bool]
        A sequence (e.g., list or 1D array) of boolean values indicating whether
        each corresponding sample was part of the target model's training set
        (True for members, False for non-members).

    Returns
    -------
    MIADataset
        The constructed dataset ready for use in Paname evaluation pipelines.
    """
    dataset = ArrowDataset.from_dict({"x": X, "y": y, "membership": membership})
    return MIADataset(dataset)


# --- Scikit-learn default dataloader


def build_scikit_dataloader(
    dataset: MIADataset,
    batch_size: int = 32,
    shuffle: bool = False,
    drop_last: bool = False,
) -> DataLoader:
    """
    DataLoader with numpy collate for scikit-learn models.

    Parameters
    ----------
    dataset : MIADataset
        The dataset to load.
    batch_size : int, default=32
        Number of samples per batch.
    shuffle : bool, default=False
        Whether to shuffle the dataset.
    drop_last : bool, default=False
        Whether to drop the last incomplete batch.

    Returns
    -------
    DataLoader
        A PyTorch DataLoader yielding (X, y) NumPy arrays.
    """

    def collate(batch):
        x_batch = np.array([item["x"] for item in batch])
        y_batch = np.array([item["y"] for item in batch])
        return x_batch, y_batch

    return DataLoader(
        dataset.huggingface_dataset,  # type: ignore
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        collate_fn=collate,
    )


# --- Huggingface default dataloader


def build_huggingface_dataloader(
    dataset: MIADataset,
    batch_size: int = 8,
    shuffle: bool = False,
    drop_last: bool = False,
) -> DataLoader:
    """DataLoader for HuggingFace language models.

    Tokenization is handled a-priori by the Huggingface Model Wrapper.

    Parameters
    ----------
    dataset : MIADataset
        The dataset to load.
    batch_size : int, default=32
        Number of samples per batch.
    shuffle : bool, default=False
        Whether to shuffle the dataset.
    drop_last : bool, default=False
        Whether to drop the last incomplete batch.

    Returns
    -------
    DataLoader
        A PyTorch DataLoader yielding huggingface BatchEncodings dicts.
    """

    return DataLoader(
        dataset.huggingface_dataset,  # type: ignore
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
    )


# --- Default PyTorch image dataloader


def build_torch_image_dataloader(
    dataset: MIADataset,
    transform: Any,
    image_column: str = "img",
    label_column: str = "label",
    batch_size: int = 32,
    shuffle: bool = False,
    drop_last: bool = False,
) -> DataLoader:
    """DataLoader for PyTorch image classifiers.

    Applies ``transform`` to PIL images at batch time and collates into
    ``(Tensor[B,C,H,W], LongTensor[B])`` tuples.

        Parameters
    ----------
    dataset : MIADataset
        The dataset to load.
    batch_size : int, default=32
        Number of samples per batch.
    shuffle : bool, default=False
        Whether to shuffle the dataset.
    drop_last : bool, default=False
        Whether to drop the last incomplete batch.

    Returns
    -------
    DataLoader
        A PyTorch DataLoader yielding torch batches on the format (X,y).
    """

    import torch

    def apply_transform(examples):
        examples["pixel_values"] = [transform(img) for img in examples[image_column]]
        return examples

    def collate(items):
        x = torch.stack([item["pixel_values"] for item in items])
        y = torch.tensor([item[label_column] for item in items], dtype=torch.long)
        return x, y

    ds = dataset.huggingface_dataset.with_transform(apply_transform)
    return DataLoader(
        ds,  # type: ignore
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        collate_fn=collate,
    )


# --- Shadow model pool builder
# TODO leverage for future TrainableShadowModelPool


def joblib_save(model: Any, path: Path) -> None:
    """Save a model with joblib. Suitable for sklearn models."""
    joblib.dump(model, path, compress=3)


def joblib_load(path: Path) -> Any:
    """Load a model with joblib. Suitable for sklearn models."""
    return joblib.load(path)


def build_local_shadow_pool(
    train_shadow: Callable,
    wrap_shadow: Callable,
    population_dataset: "MIADataset",
    save_fn: Callable[[Any, Path], None],
    load_fn: Callable[[Path], Any],
    model_ext: str,
    n_shadow: int = 12,
    cache_dir: Optional[str | Path] = None,
    seed: int = 0,
) -> "LocalModelShadowModelPool":
    """Train shadow models on resampled subsets and return a ready-to-use pool.

    Parameters
    ----------
    train_shadow
        Callable that takes an ``MIADataset`` and returns a trained model.
        Typically ``zoo_entry._train_shadow``.
    wrap_shadow
        Callable that takes a raw model and returns a wrapped estimator.
        Typically ``zoo_entry._load_wrapper``.
    population_dataset
        The full population dataset to resample from.
    save_fn
        Callable ``(model, path) -> None`` to persist a trained model.
    load_fn
        Callable ``(path) -> model`` to reload a persisted model.
    model_ext
        File extension for saved models (e.g. ``".joblib"``, ``".pth"``).
    n_shadow
        Number of shadow models to train.
    cache_dir
        Directory to save trained models. Defaults to
        ``<project_root>/.cache/shadow_pool``.
    seed
        Random seed for resampling.

    Returns
    -------
    LocalModelShadowModelPool
        A shadow model pool ready for use with ``ShadowAttackModelMIA``.
    """

    logger = logging.getLogger(__name__)

    # Resolve cache directory
    if cache_dir is None:
        cache_dir = SHADOW_POOL_CACHE_DIR
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    n_pop = len(population_dataset)
    indices_list = resampling_indices_strict_half(n_shadow, n_pop, seed=seed)

    model_paths = []
    membership_masks = []

    for i, indices in enumerate(indices_list):
        path = cache_dir / f"shadow_{i}{model_ext}"
        membership_masks.append(indices_to_mask(list(indices), n_pop))
        model_paths.append(path)

        if path.exists():
            # TODO be watchful of possible silent mismatches between cached models and provided dataset
            # (e.g. if the population dataset changed since the models were trained).
            # Could add some hash/checksum mechanism (of the Zooentry card ?)in the future if this becomes
            # an issue.
            logger.info("Loaded cached shadow model %d/%d ← %s", i + 1, n_shadow, path)
            continue

        # Train and save
        subset_ds = population_dataset.huggingface_dataset.select(indices)
        subset_mia = MIADataset(subset_ds)
        model = train_shadow(subset_mia)
        save_fn(model, path)
        logger.info("Trained shadow model %d/%d → %s", i + 1, n_shadow, path)

    resampling_details = ResamplingDetails(membership_masks=membership_masks)

    return LocalModelShadowModelPool(
        resampling_details=resampling_details,
        model_paths=model_paths,
        model_loader=load_fn,
        model_wrapper=wrap_shadow,
    )
