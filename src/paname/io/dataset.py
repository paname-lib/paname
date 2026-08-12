# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense


"""Dataset wrappers and dataloader utilities for MIA tasks.

This module provides the `MIADataset` wrapper to ensure datasets contain
required features for Membership Inference Attacks, and utilities to enforce
deterministic data loading.
"""

import logging
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol

import datasets
import pandas as pd

from paname.typing import BatchT_co


logger = logging.getLogger(name="paname")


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


@dataclass
class AIADataset:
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
    ds: pandas.DataFrame
    y_attribute: int | str
    y_attribute_values: list
    sensitive_attributes: list
    sensitive_attributes_values: dict

    def __post_init__(self):
        self._ensure_sensitive_attributes()

    def _ensure_sensitive_attributes(self) -> None:
        """Validate that the dataset contains the required membership column.

        Raises
        ------

        KeyError
            If the required column is missing from the dataset features.
        """

        if self.sensitive_attributes is None or len(self.sensitive_attributes) == 0:
            raise KeyError("Dataset has no sensitive attributes to infer.")
        # TODO: type error if not a boolean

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
