# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense


"""Dataset wrappers and dataloader utilities for MIA tasks.

This module provides the `PanameDataset` wrapper to ensure datasets contain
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


logger = logging.getLogger(__name__)


class InvalidMembershipError(ValueError):
    """Raised when the membership feature is missing or malformed."""


@dataclass
class PanameDataset:
    """Encapsulate a Hugging Face or PyTorch dataset object.

    May be further extended later (other format, viewers).

    Parameters
    ----------

    ds : datasets.Dataset or torch.utils.data.Dataset
        The underlying Hugging Face dataset (arrow table) or PyTorch dataset instance.
        Must expose one binary membership label per sample (``bool``)
        via a ``membership`` attribute or column.

    Attributes
    ----------

    REQUIRED_COLUMN : str
        The name of the column that must exist in the dataset (default is "membership").

    Warnings
    --------

    Construction of the wrapper is tolerant: if the membership labels are missing
    or have an unexpected format, a warning is logged and the dataset can still
    be wrapped. The strict validation (``InvalidMembershipError`` below) is
    raised only when the ``membership`` property is actually accessed, i.e. when
    the labels are needed by an attack.

    Raises
    ------

    InvalidMembershipError
        On ``membership`` access, if the wrapped dataset exposes neither a
        ``membership`` attribute nor a ``membership`` column, or if the labels
        are not a 1D boolean/numeric vector of length ``len(dataset)``
        containing only finite binary values (``False``/``True`` or ``0``/``1``).
    """

    REQUIRED_COLUMN = "membership"
    ds: datasets.Dataset | TorchDataset

    def __post_init__(self):
        self._log_dataset_format()
        self._ensure_column()
        try:
            self._validate_membership(self._get_raw_membership())
        except InvalidMembershipError as error:
            logger.warning(
                "Could not validate the '%s' feature during construction; the dataset "
                "will fail when membership labels are accessed: %s",
                self.REQUIRED_COLUMN,
                error,
            )
        self._ensure_balanced()

    @property
    def dataset_info(self) -> dict[str, object]:
        """Describe the wrapped dataset for logging purposes."""
        info: dict[str, object] = {
            "type": type(self.ds).__name__,
            "n_samples": len(self),
        }
        if isinstance(self.ds, datasets.Dataset):
            info["feature_types"] = {name: str(feature) for name, feature in self.ds.features.items()}
        return info

    def _log_dataset_format(self) -> None:
        """Log the dataset type and per-column types, not the first observation."""
        info = self.dataset_info
        if "feature_types" in info:
            logger.info(
                "Dataset format: type=%s, n_samples=%s, feature_types=%s",
                info["type"],
                info["n_samples"],
                info["feature_types"],
            )
        else:
            logger.info(
                "Dataset format: type=%s, n_samples=%s",
                info["type"],
                info["n_samples"],
            )

    def _get_raw_membership(self) -> object:
        """Return the raw membership labels from the wrapped dataset.

        Falls back from a ``membership`` attribute/property to the ``membership``
        column (columnar backends).

        Raises
        ------

        InvalidMembershipError
            If neither a ``membership`` attribute nor a ``membership`` column is
            available.
        """
        if hasattr(self.ds, self.REQUIRED_COLUMN):
            return getattr(self.ds, self.REQUIRED_COLUMN)
        if self.REQUIRED_COLUMN in getattr(self.ds, "column_names", ()):
            return self.ds[self.REQUIRED_COLUMN]
        raise InvalidMembershipError(f"Dataset has no '{self.REQUIRED_COLUMN}' feature.")

    def _ensure_column(self) -> None:
        """Ensure the wrapped dataset exposes the membership labels.

        Membership may be exposed either as a ``membership`` attribute (property)
        on the wrapped dataset, or as a ``membership`` column (columnar backends
        such as HuggingFace / sklearn Arrow datasets).

        This check is *not* fatal: any failure to detect the labels (missing
        feature, or backend that cannot be inspected) is reported through a
        warning so the wrapper can still be constructed and inspected. The
        ``membership`` property raises a clear error only when the labels are
        actually accessed.

        Detection is delegated to ``_get_raw_membership``, the single place that
        knows how to read the labels (attribute vs. column) from the wrapped
        backend, so it is not re-implemented here.
        """
        try:
            self._get_raw_membership()
        except InvalidMembershipError:
            logger.warning(
                "Dataset has no '%s' feature; membership labels are unavailable. "
                "Add a boolean or numeric (0/1) '%s' column or attribute before "
                "running a membership inference attack.",
                self.REQUIRED_COLUMN,
                self.REQUIRED_COLUMN,
            )
        except Exception as error:  # noqa: BLE001 - any backend quirk must not crash wrapping
            logger.warning(
                "Could not inspect the dataset for a '%s' feature: %s",
                self.REQUIRED_COLUMN,
                error,
            )

    def _validate_membership(self, raw_membership: object) -> np.ndarray:
        """Validate membership labels and normalize them to a 1D boolean array."""
        try:
            membership = np.asarray(raw_membership)
        except ValueError as error:
            raise InvalidMembershipError("Membership labels must form a homogeneous 1D array.") from error

        if membership.dtype.kind not in ("b", "i", "u", "f"):
            raise InvalidMembershipError(
                f"Membership labels must be booleans or 0/1 numbers, got dtype {membership.dtype}."
            )
        if membership.ndim != 1:
            raise InvalidMembershipError(
                f"Membership labels must be a 1D array, got {membership.ndim}D array with shape {membership.shape}."
            )
        n_samples = len(self)
        if len(membership) != n_samples:
            raise InvalidMembershipError(
                f"Membership labels length ({len(membership)}) does not match dataset length ({n_samples})."
            )
        if membership.dtype.kind != "b" and not np.all((membership == 0) | (membership == 1)):
            raise InvalidMembershipError("Membership labels must contain only binary values (False/True or 0/1).")

        return membership.astype(bool, copy=False)

    def _ensure_balanced(self) -> None:
        """Check if the dataset is balanced, log a warning otherwise.

        Silent (no-op) when the membership labels cannot be resolved, so a
        wrongly-formatted dataset does not crash construction.
        """
        try:
            member = self.membership
        except InvalidMembershipError:
            return

        total = len(member)
        if total == 0:
            logger.warning("No members in the dataset (maybe a placeholder)")
        else:
            r = len(member[member == 1]) / total

            if r <= 0.4 or r >= 0.6:
                logger.warning("MIA dataset is imbalanced (members/non members distribution is %.2f / %.2f)", r, 1 - r)

    @property
    def membership(self) -> np.ndarray:
        """Boolean membership labels for every sample.

        This is the canonical way to access membership across all backends.
        Backends exposing a ``membership`` property (e.g. the PyTorch datasets)
        return it lazily; columnar backends (HuggingFace / sklearn Arrow) fall
        back to the ``membership`` column. Labels are validated on every access
        (so mutations to the underlying dataset are caught) and normalized to
        ``bool``.

        Raises
        ------

        InvalidMembershipError
            If the membership feature is missing or malformed.

        Returns
        -------

        res : np.ndarray
            Boolean array of shape ``(n_samples,)``.
        """
        self._ensure_column()
        return self._validate_membership(self._get_raw_membership())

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


def split_calibration_and_audit(mia_dataset: PanameDataset) -> tuple[PanameDataset, PanameDataset]:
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

    mia_dataset : PanameDataset
        Full dataset containing both members and non-members.

    Returns
    -------

    tuple[PanameDataset, PanameDataset]
        ``(calibration_dataset, audit_dataset)`` — each with a balanced
        member / non-member split.
    """
    hf_dataset = cast(datasets.Dataset, mia_dataset.ds)
    dataset_members = PanameDataset(hf_dataset.filter(lambda x: x["membership"] == 1))
    dataset_nonmembers = PanameDataset(hf_dataset.filter(lambda x: x["membership"] == 0))
    n_members = len(dataset_members)
    n_nonmembers = len(dataset_nonmembers)

    members_hf = cast(datasets.Dataset, dataset_members.ds)
    nonmembers_hf = cast(datasets.Dataset, dataset_nonmembers.ds)

    # First half of both members and non-members for calibration
    dataset_calibration = PanameDataset(
        datasets.concatenate_datasets(
            [
                members_hf.select(range(n_members // 2)),
                nonmembers_hf.select(range(n_nonmembers // 2)),
            ]
        )
    )

    # Second half of both members and non-members for audit
    dataset_audit = PanameDataset(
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
    Protocol for functions that create dataloaders from PanameDataset.

    Important:
        For MIA signal extraction, the dataloader must preserve sample ordering.
        Use shuffle=False and drop_last=False to avoid label misalignment.

        raise_if_non_deterministic_dataloader can be used for this purpose.
    """

    def __call__(self, dataset: PanameDataset) -> Iterable[BatchT_co]:
        """Create a dataloader from the given dataset.

        Parameters
        ----------

        dataset : PanameDataset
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
