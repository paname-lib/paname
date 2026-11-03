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
import numpy as np
from torch.utils.data import DataLoader as TorchDataLoader
from torch.utils.data import Dataset as TorchDataset
from tqdm import tqdm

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
        self._ensure_balanced()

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

    def _ensure_balanced(self) -> None:
        """Check if the dataset is balanced, log a warning otherwise."""
        member = self.membership

        total = len(member)
        try:
            r = len(member[member == 1]) / total

            if r <= 0.4 or r >= 0.6:
                logging.warning(
                    f"MIA dataset is imbalanced (members/non members distribution is {r:.2f} / {(1 - r):.2f})"
                )
        except ZeroDivisionError:
            pass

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


def split_calibration_and_audit(mia_dataset: MIADataset) -> tuple[MIADataset, MIADataset]:
    """Build the offline calibration and audit datasets from a whole MIA dataset.

    Members and non-members are each split in half: the first half of both
    groups forms the calibration dataset, the second half forms the audit
    dataset, so both splits keep the same member / non-member balance. Other
    automatic split strategies are possible (e.g. a non-member-only
    population, as in the LiRA/RMIA use-case); this one also works when the
    dataset contains members.

    The wrapped dataset must support Hugging Face ``filter`` / ``select``
    operations (i.e. be a ``datasets.Dataset``).

    Parameters
    ----------

    mia_dataset : MIADataset
        Full dataset containing both members and non-members.

    Returns
    -------

    tuple[MIADataset, MIADataset]
        ``(calibration_dataset, audit_dataset)`` — each with a balanced
        member / non-member split.
    """
    hf_dataset = cast(datasets.Dataset, mia_dataset.ds)
    dataset_members = MIADataset(hf_dataset.filter(lambda x: x["membership"] == 1))
    dataset_nonmembers = MIADataset(hf_dataset.filter(lambda x: x["membership"] == 0))
    n_members = len(dataset_members)
    n_nonmembers = len(dataset_nonmembers)

    members_hf = cast(datasets.Dataset, dataset_members.ds)
    nonmembers_hf = cast(datasets.Dataset, dataset_nonmembers.ds)

    # First half of both members and non-members for calibration
    dataset_calibration = MIADataset(
        datasets.concatenate_datasets(
            [
                members_hf.select(range(n_members // 2)),
                nonmembers_hf.select(range(n_nonmembers // 2)),
            ]
        )
    )

    # Second half of both members and non-members for audit
    dataset_audit = MIADataset(
        datasets.concatenate_datasets(
            [
                members_hf.select(range(n_members // 2, n_members)),
                nonmembers_hf.select(range(n_nonmembers // 2, n_nonmembers)),
            ]
        )
    )

    return dataset_calibration, dataset_audit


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


class DataLoader(TorchDataLoader[BatchT_co]):
    """Torch DataLoader whose iteration is wrapped in a tqdm progress bar."""

    def __iter__(self):  # type: ignore[override]
        try:
            n_samples = len(cast(Sized, self.dataset))
        except TypeError:
            n_samples = None

        step = self.batch_size or 1

        with tqdm(total=n_samples) as progress_instance:
            for it in super().__iter__():
                yield it
                if n_samples is not None:
                    progress_instance.update(min(step, n_samples - progress_instance.n))
                else:
                    progress_instance.update(step)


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
