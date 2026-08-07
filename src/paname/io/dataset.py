# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense


"""Dataset wrappers and dataloader utilities for MIA tasks.

This module provides the `MIADataset` wrapper to ensure datasets contain
required features for Membership Inference Attacks, and utilities to enforce
deterministic data loading.
"""

import logging
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any, Protocol, Self

import datasets

from paname.typing import BatchT_co


logger = logging.getLogger(name="paname")
_MISSING_COLUMN = object()


@dataclass
class MIADataset:
    """Encapsulate a Huggingface dataset (arrow table) object.

    May be further extended later (other format, viewers).

    Parameters
    ----------

    ds : datasets.Dataset
        The underlying Hugging Face dataset instance.

    Attributes
    ----------

    REQUIRED_COLUMN : str
        The name of the column that must exist in the dataset (default is "membership").
    """

    REQUIRED_COLUMN = "membership"
    ds: datasets.Dataset  # TODO handle also DatasetDict ?

    def __post_init__(self):
        self._ensure_column()

    @classmethod
    def create_dataset(
        cls,
        membership: Any,
        x: Any = _MISSING_COLUMN,
        y: Any = _MISSING_COLUMN,
        **columns: Any,
    ) -> Self:
        """Create a MIA dataset from column values.

        Parameters
        ----------

        membership : scalar or array-like
            Whether each sample is a member of the training dataset. A scalar
            value is repeated for every sample.
        x : array-like, optional
            The input samples.
        y : array-like, optional
            The labels associated with the input samples.
        **columns : Any
            Additional columns to include in the dataset.

        Returns
        -------

        res : MIADataset
            A MIA dataset containing the provided columns.
        """
        dataset_columns = {}
        if x is not _MISSING_COLUMN:
            dataset_columns["x"] = x
        if y is not _MISSING_COLUMN:
            dataset_columns["y"] = y
        dataset_columns.update(columns)
        if not isinstance(membership, Iterable) or isinstance(membership, (str, bytes)):
            if not dataset_columns:
                raise ValueError("A data column is required when membership is a scalar.")
            first_column = next(iter(dataset_columns.values()))
            membership = [membership] * len(first_column)
        dataset_columns["membership"] = membership
        return cls(datasets.Dataset.from_dict(dataset_columns))

    @classmethod
    def create_dataset_from_generator(
        cls,
        generator: Callable[..., Iterable[dict[str, Any]]],
        **kwargs: Any,
    ) -> Self:
        """Create a MIA dataset from a generator of samples.

        Parameters
        ----------

        generator : callable
            A callable returning an iterable of sample dictionaries. Each sample
            must contain a ``membership`` value.
        **kwargs : Any
            Additional arguments passed to ``datasets.Dataset.from_generator``.

        Returns
        -------

        res : MIADataset
            A MIA dataset containing the samples yielded by ``generator``.
        """
        return cls(datasets.Dataset.from_generator(generator, **kwargs))

    def _ensure_column(self) -> None:
        """Validate that the dataset contains the required membership column.

        Raises
        ------

        KeyError
            If the required column is missing from the dataset features.
        """

        if self.REQUIRED_COLUMN not in self.ds.column_names:
            raise KeyError("Dataset has no 'membership' feature.")
        # TODO: type error if not a boolean

    @property
    def huggingface_dataset(self) -> datasets.Dataset:
        """Retrieve the underlying Hugging Face dataset.

        Returns
        -------

        res : datasets.Dataset
            The wrapped dataset object.
        """
        return self.ds

    # methods to behave like wrapped dataset
    def __len__(self):
        """Return the number of samples in the dataset.

        Returns
        -------

        res : int
            The length of the dataset.
        """
        return len(self.ds)

    def __getitem__(self, item):
        """Retrieve a sample or slice from the dataset.

        Parameters
        ----------

        item : int or slice
            The index or slice of the data to retrieve.

        Returns
        -------

        res : dict or list of dict
            The data sample(s).
        """
        return self.ds[item]


class DataloaderBuilder(Protocol[BatchT_co]):
    """
    Protocol for functions that create dataloaders from MIADataset.

    Important:
        For MIA signal extraction, the dataloader must preserve sample ordering.
        Use shuffle=False and drop_last=False to avoid label misalignment.

        raise_if_non_deterministic_dataloader can be used for this purpose.
    """

    def __call__(self, dataset: MIADataset) -> Iterable[BatchT_co]:
        """Create a dataloader from the given dataset.

        Parameters
        ----------

        dataset : MIADataset
            The source dataset wrapper.

        Returns
        -------

        res : Iterable[BatchT]
            An iterable that yields batches of data.
        """
        ...


def raise_if_non_deterministic_dataloader(dataloader: Iterable[BatchT_co]) -> None:
    """Check if a dataloader appears to be non-deterministic.

    This function verifies that the dataloader is compatible with MIA requirements
    by checking for shuffling or dropped samples.
    #TODO only works in the pytorch case for now. To work on non-pytorch, should see the dataloader_factory as input ?

    Parameters
    ----------

    dataloader : Iterable[BatchT]
        The dataloader object to inspect.

    Raises
    ------

    ValueError
        If the dataloader is not a PyTorch DataLoader, or if it is configured
        with `shuffle=True` or `drop_last=True`.
    """

    from torch.utils.data import DataLoader, RandomSampler

    # Handle only pytorch for now
    if not isinstance(dataloader, DataLoader):
        raise ValueError(
            "Dataloader determinism could not be checked (non-PyTorch dataloader). "
            "Ensure stable ordering: no drop_last, no shuffle."
        )

    # Check for shuffle (PyTorch DataLoader only)
    if hasattr(dataloader, "sampler"):
        if isinstance(dataloader.sampler, RandomSampler):  # type: ignore
            raise ValueError(
                "Non-deterministic dataloader detected:\n- "
                "DataLoader uses shuffle=True (RandomSampler). "
                "This causes label misalignment in MIA."
            )

    # Check for drop_last (Pytorch Dataloader only)
    if getattr(dataloader, "drop_last", False):
        raise ValueError(
            "Non-deterministic dataloader detected:\n- "
            "DataLoader has drop_last=True. "
            "This causes missing samples in MIA."
        )
