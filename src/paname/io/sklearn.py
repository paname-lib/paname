# SPDX-FileCopyrightText: 2026 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Helpers for building PANAME inputs from scikit-learn datasets."""

import numpy as np
import numpy.typing as npt
from datasets import Dataset as ArrowDataset

from paname.io.dataset import DataLoader, DataloaderBuilder, PanameDataset
from paname.typing import SklearnBatch
from paname.utils.seeding import make_torch_generator


FULL_DATASET_BATCH_SIZE = -1
SklearnDataloaderBuilder = DataloaderBuilder[SklearnBatch]


def _validate_split(X: npt.ArrayLike, y: npt.ArrayLike, split_name: str) -> tuple[np.ndarray, np.ndarray]:
    X_array = np.asarray(X)
    y_array = np.asarray(y)
    if X_array.ndim == 0 or y_array.ndim == 0:
        raise ValueError(f"{split_name} features and labels must have a sample dimension.")
    if len(X_array) != len(y_array):
        raise ValueError(f"{split_name} features and labels have different lengths: {len(X_array)} and {len(y_array)}.")
    return X_array, y_array


def _prepare_optional_splits(
    X_train: npt.ArrayLike | None,
    y_train: npt.ArrayLike | None,
    X_test: npt.ArrayLike | None,
    y_test: npt.ArrayLike | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Validate provided splits and create compatible empty arrays for omitted ones."""
    if (X_train is None) != (y_train is None):
        raise ValueError("X_train and y_train must either both be provided or both be omitted.")
    if (X_test is None) != (y_test is None):
        raise ValueError("X_test and y_test must either both be provided or both be omitted.")
    if X_train is None and X_test is None:
        raise ValueError("At least one train or test split must be provided.")

    if X_train is not None and y_train is not None:
        X_train_array, y_train_array = _validate_split(X_train, y_train, "Training")
    else:
        assert X_test is not None and y_test is not None
        X_test_array, y_test_array = _validate_split(X_test, y_test, "Test")
        X_train_array = np.empty((0, *X_test_array.shape[1:]), dtype=X_test_array.dtype)
        y_train_array = np.empty((0, *y_test_array.shape[1:]), dtype=y_test_array.dtype)
        return X_train_array, y_train_array, X_test_array, y_test_array

    if X_test is not None and y_test is not None:
        X_test_array, y_test_array = _validate_split(X_test, y_test, "Test")
    else:
        X_test_array = np.empty((0, *X_train_array.shape[1:]), dtype=X_train_array.dtype)
        y_test_array = np.empty((0, *y_train_array.shape[1:]), dtype=y_train_array.dtype)

    return X_train_array, y_train_array, X_test_array, y_test_array


def make_mia_dataset_sklearn(
    X_train: npt.ArrayLike | None = None,
    y_train: npt.ArrayLike | None = None,
    X_test: npt.ArrayLike | None = None,
    y_test: npt.ArrayLike | None = None,
) -> PanameDataset:
    """Build a :class:`PanameDataset` from a scikit-learn train/test split.

    Training samples are marked as members and test samples as non-members.
    Their original order is preserved, with all training samples first.

    Parameters
    ----------
    X_train, y_train : array-like or None
        Features and labels used to train the target model. Both may be omitted.
    X_test, y_test : array-like or None
        Features and labels not used to train the target model. Both may be omitted.

    Returns
    -------
    PanameDataset
        A dataset with ``x``, ``y``, and boolean ``membership`` columns.

    Raises
    ------
    ValueError
        If features and labels from a split have different lengths, have no
        sample dimension, or if the combined dataset is empty.
    """

    X_train_array, y_train_array, X_test_array, y_test_array = _prepare_optional_splits(
        X_train, y_train, X_test, y_test
    )

    if len(X_train_array) + len(X_test_array) == 0:
        raise ValueError("The train/test split must contain at least one sample.")

    try:
        X = np.concatenate((X_train_array, X_test_array), axis=0)
    except ValueError as error:
        raise ValueError("Training and test feature arrays must have compatible shapes.") from error
    try:
        y = np.concatenate((y_train_array, y_test_array), axis=0)
    except ValueError as error:
        raise ValueError("Training and test label arrays must have compatible shapes.") from error

    membership = np.concatenate(
        (
            np.ones(len(X_train_array), dtype=bool),
            np.zeros(len(X_test_array), dtype=bool),
        )
    )
    return PanameDataset(ArrowDataset.from_dict({"x": X, "y": y, "membership": membership}))


def make_dataloader_builder_sklearn(
    batch_size: int = FULL_DATASET_BATCH_SIZE,
    seed: int | None = None,
) -> SklearnDataloaderBuilder:
    """Create a scikit-learn-compatible dataloader builder.

    Parameters
    ----------
    batch_size : int, default=-1
        Number of samples per batch. ``-1`` loads the entire dataset as one
        batch, matching common scikit-learn workflows.
    seed : int or None, default=None
        Seed for the loader's local PyTorch generator. Iterating the loader
        leaves the global PyTorch RNG unchanged.

    Returns
    -------
    DataloaderBuilder[SklearnBatch]
        A builder yielding ``(X, y)`` NumPy array tuples.

    Raises
    ------
    ValueError
        If ``batch_size`` is neither ``-1`` nor a positive integer.
    """

    if batch_size != FULL_DATASET_BATCH_SIZE and batch_size <= 0:
        raise ValueError("batch_size must be -1 or a positive integer.")

    def dataloader_builder(dataset: PanameDataset) -> DataLoader[SklearnBatch]:
        effective_batch_size = len(dataset) if batch_size == FULL_DATASET_BATCH_SIZE else batch_size
        if effective_batch_size == 0:
            raise ValueError("Cannot build a dataloader for an empty dataset.")

        def collate(batch: list[dict]) -> SklearnBatch:
            X_batch = np.asarray([item["x"] for item in batch])
            y_batch = np.asarray([item["y"] for item in batch])
            return X_batch, y_batch

        return DataLoader(
            dataset.ds,  # type: ignore[arg-type]
            batch_size=effective_batch_size,
            shuffle=False,
            generator=make_torch_generator(seed),
            drop_last=False,
            collate_fn=collate,
        )

    return dataloader_builder


def make_sklearn_mia_inputs(
    X_train: npt.ArrayLike | None = None,
    y_train: npt.ArrayLike | None = None,
    X_test: npt.ArrayLike | None = None,
    y_test: npt.ArrayLike | None = None,
    batch_size: int = FULL_DATASET_BATCH_SIZE,
    seed: int | None = None,
) -> tuple[PanameDataset, SklearnDataloaderBuilder]:
    """Build both PANAME inputs needed for a scikit-learn MIA workflow:
        - the PanameDataset containing the train and test data
        - the function that will load the dataloader during the MIA
    Returns
    -------
    tuple[PanameDataset, DataloaderBuilder[SklearnBatch]]
        The membership-labelled dataset and its deterministic dataloader
        builder.
    """

    dataset = make_mia_dataset_sklearn(X_train, y_train, X_test, y_test)
    dataloader = make_dataloader_builder_sklearn(batch_size=batch_size, seed=seed)
    return dataset, dataloader
