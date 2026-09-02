# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense


"""Dataset wrappers and dataloader utilities for MIA tasks.

This module provides the `MIADataset` wrapper to ensure datasets contain
required features for Membership Inference Attacks, and utilities to enforce
deterministic data loading.
"""

import logging
from collections.abc import Iterable, Sized
from dataclasses import dataclass
from typing import Protocol, cast

import datasets
import pandas as pd
import numpy as np
from torch.utils.data import Dataset as TorchDataset

from paname.typing import BatchT_co


logger = logging.getLogger(name="paname")


@dataclass
class MIADataset:
    """Encapsulate a Hugging Face or PyTorch dataset object.

    May be further extended later (other format, viewers).

    Parameters
    ----------

    ds : datasets.Dataset or torch.utils.data.Dataset
        The underlying Hugging Face dataset (arrow table) or PyTorch dataset instance.

    Attributes
    ----------

    REQUIRED_COLUMN : str
        The name of the column that must exist in the dataset (default is "membership").
    """

    REQUIRED_COLUMN = "membership"
    ds: datasets.Dataset | TorchDataset  # TODO handle also DatasetDict ?

    def __post_init__(self):
        self._ensure_column()

    def _ensure_column(self) -> None:
        """Validate that the wrapped dataset exposes the membership labels.

        Membership may be exposed either as a ``membership`` attribute (property)
        on the wrapped dataset, or as a ``membership`` column (columnar backends
        such as HuggingFace / sklearn Arrow datasets).

        Raises
        ------

        KeyError
            If the membership labels are missing from the wrapped dataset.
        """

        has_membership_attr = hasattr(self.ds, "membership")
        has_membership_column = self.REQUIRED_COLUMN in getattr(self.ds, "column_names", ())
        if not (has_membership_attr or has_membership_column):
            raise KeyError("Dataset has no 'membership' feature.")
        # TODO: type error if not a boolean

    @property
    def membership(self) -> np.ndarray:
        """Boolean membership labels for every sample.

        This is the canonical way to access membership across all backends.
        Backends exposing a ``membership`` property (e.g. the PyTorch datasets)
        return it lazily; columnar backends (HuggingFace / sklearn Arrow) fall
        back to the ``membership`` column.

        Returns
        -------

        res : np.ndarray
            Boolean array of shape ``(n_samples,)``.
        """
        member = getattr(self.ds, "membership", None)
        if member is None:
            return np.asarray(self.ds["membership"])
        return np.asarray(member)

    # methods to behave like wrapped dataset
    def __len__(self):
        """Return the number of samples in the dataset.

        Returns
        -------

        res : int
            The length of the dataset.
        """
        # PyTorch's base Dataset does not declare __len__, but every backend
        # wrapped here (Hugging Face, sklearn, torch MIA wrappers) implements it.
        return len(cast(Sized, self.ds))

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
    """
    TODO
    """

    ds: pandas.DataFrame #TODO tensor (no columns) ? hf dataset (check compatibility)?
    y_attribute: str #TODO for now only column index, also column name ?
    y_attribute_values: list
    target_attributes_values: dict

    def __post_init__(self):
        self._ensure_sensitive_attributes()

    def _ensure_sensitive_attributes(self) -> None:
        """
        TODO
        """

        #TODO tests -> do sensitive attributes exist in the dataset ?
        return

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

    def drop_y_column(self):
        """Retrieve the dataset without the y column.

        Returns
        -------

        res : pandas.DataFrame
            The dataset without the y column.
        """
        return self.ds.drop(columns=self.y_attribute)
    
    def get_y_column(self):
        """Retrieve the y column.

        Returns
        -------

        res : pandas.DataFrame
            The y column.
        """
        return self[self.y_attribute]

    def get_column_index(self, column):
        """Retrieve a column index from a column name.

        Parameters
        ----------

        column : str
            The name of the column to retrieve the index of.

        Returns
        -------

        res : int
            The index of the column.
        """
        return self.ds.columns.get_loc(column)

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
    if hasattr(dataloader, "sampler") and isinstance(dataloader.sampler, RandomSampler):  # type: ignore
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
