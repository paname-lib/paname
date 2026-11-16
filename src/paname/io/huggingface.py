# SPDX-FileCopyrightText: 2026 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Helpers for building PANAME inputs from Hugging Face datasets."""

from collections.abc import Callable
from typing import Any

from datasets import Dataset, DatasetDict, concatenate_datasets, load_dataset

from paname.io.dataset import DataLoader, DataloaderBuilder, PanameDataset
from paname.utils.seeding import make_torch_generator


DEFAULT_BATCH_SIZE = 8
HuggingfaceDataloaderBuilder = DataloaderBuilder[Any]


def _with_membership(dataset: Dataset, membership: bool) -> Dataset:
    if PanameDataset.REQUIRED_COLUMN in dataset.column_names:
        raise ValueError("Input datasets must not already contain a 'membership' column.")
    return dataset.add_column(PanameDataset.REQUIRED_COLUMN, [membership] * len(dataset))


def make_mia_dataset_huggingface(
    train_dataset: Dataset | None = None,
    test_dataset: Dataset | None = None,
) -> PanameDataset:
    """Build a :class:`PanameDataset` from Hugging Face train/test datasets.

    Training samples are marked as members and test samples as non-members.
    Their original order is preserved, with all training samples first. Either
    split may be omitted, but the resulting dataset must contain at least one
    sample.

    Parameters
    ----------
    train_dataset : datasets.Dataset or None
        Samples used to train the target model.
    test_dataset : datasets.Dataset or None
        Samples not used to train the target model.

    Returns
    -------
    PanameDataset
        A dataset containing the source columns and a boolean ``membership``
        column.

    Raises
    ------
    ValueError
        If both splits are omitted, the combined dataset is empty, an input
        already has a ``membership`` column, or the split schemas differ.
    """

    if train_dataset is None and test_dataset is None:
        raise ValueError("At least one train or test split must be provided.")

    labelled_splits = []
    if train_dataset is not None:
        labelled_splits.append(_with_membership(train_dataset, True))
    if test_dataset is not None:
        labelled_splits.append(_with_membership(test_dataset, False))

    if sum(len(split) for split in labelled_splits) == 0:
        raise ValueError("The train/test split must contain at least one sample.")

    try:
        dataset = labelled_splits[0] if len(labelled_splits) == 1 else concatenate_datasets(labelled_splits)
    except (TypeError, ValueError) as error:
        raise ValueError("Training and test datasets must have compatible schemas.") from error
    return PanameDataset(dataset)


def make_dataloader_builder_huggingface(
    batch_size: int = DEFAULT_BATCH_SIZE,
    collate_fn: Callable[[list[dict]], Any] | None = None,
    seed: int | None = None,
) -> HuggingfaceDataloaderBuilder:
    """Create a deterministic dataloader builder for Hugging Face datasets.

    Parameters
    ----------
    batch_size : int, default=8
        Number of samples per batch.
    collate_fn : callable or None, default=None
        Optional function used to collate a list of samples into a batch.
    seed : int or None, default=None
        Seed for the loader's local PyTorch generator. Does not seed custom collation.
        Iterating the loader leaves the global PyTorch RNG unchanged.

    Returns
    -------
    HuggingfaceDataloaderBuilder
        A builder yielding batches in dataset order without dropping samples.
    """

    if batch_size <= 0:
        raise ValueError("batch_size must be a positive integer.")

    def dataloader_builder(dataset: PanameDataset) -> DataLoader:
        return DataLoader(
            dataset.ds,  # type: ignore[arg-type]
            batch_size=batch_size,
            shuffle=False,
            generator=make_torch_generator(seed),
            drop_last=False,
            collate_fn=collate_fn,
        )

    return dataloader_builder


def make_mia_inputs_huggingface(
    train_dataset: Dataset | None = None,
    test_dataset: Dataset | None = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
    collate_fn: Callable[[list[dict]], Any] | None = None,
    seed: int | None = None,
) -> tuple[PanameDataset, HuggingfaceDataloaderBuilder]:
    """Build both PANAME inputs needed for a Hugging Face MIA workflow.

    Returns
    -------
    tuple[PanameDataset, HuggingfaceDataloaderBuilder]
        The membership-labelled dataset and its dataloader builder.
    """

    dataset = make_mia_dataset_huggingface(train_dataset, test_dataset)
    dataloader = make_dataloader_builder_huggingface(batch_size=batch_size, collate_fn=collate_fn, seed=seed)
    return dataset, dataloader


def load_imdb_dataset(seed: int, n_train: int, n_test: int) -> DatasetDict:
    """Load shuffled subsets of the ``stanfordnlp/imdb`` reviews dataset.

    Downloads the dataset from the Hugging Face Hub, keeps only the ``text``
    column, and returns ``n_train`` shuffled train reviews and ``n_test``
    shuffled test reviews.

    Parameters
    ----------

    seed : int
        Shuffle seed for the train split (the test split is shuffled with
        ``seed - 1``).
    n_train : int
        Number of train reviews to keep.
    n_test : int
        Number of test reviews to keep.

    Returns
    -------

    DatasetDict
        A dataset with ``train`` and ``test`` splits in ``text`` format.
    """
    imdb_dataset = load_dataset("stanfordnlp/imdb")
    imdb_dataset.set_format(columns=["text"])  # type: ignore
    return DatasetDict(
        {
            "train": imdb_dataset["train"].shuffle(seed=seed).select(range(n_train)),  # type: ignore
            "test": imdb_dataset["test"].shuffle(seed=seed - 1).select(range(n_test)),  # type: ignore
        }
    )
