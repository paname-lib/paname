# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

import logging
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol, TypeVar

import datasets


logger = logging.getLogger(name="paname")


@dataclass
class MIADataset:
    """Encapsulate a Huggingface dataset (arrow table) object. May be further extended later (other format, viewers)."""

    REQUIRED_COLUMN = "membership"
    ds: datasets.Dataset  # TODO handle also DatasetDict ?

    def __post_init__(self):
        self._ensure_column()

    def _ensure_column(self) -> None:
        if self.REQUIRED_COLUMN not in self.ds.column_names:
            raise KeyError("Dataset has no 'membership' feature.")
        # TODO: type error if not a boolean

    @property
    def huggingface_dataset(self) -> datasets.Dataset:
        return self.ds

    # methods to behave like wrapped dataset
    def __len__(self):
        return len(self.ds)

    def __getitem__(self, item):
        return self.ds[item]


BatchT = TypeVar("BatchT", covariant=True)


class DataloaderBuilder(Protocol[BatchT]):
    """
    Protocol for functions that create dataloaders from MIADataset.

    Important:
        For MIA signal extraction, the dataloader must preserve sample ordering.
        Use shuffle=False and drop_last=False to avoid label misalignment.

        raise_if_non_deterministic_dataloader can be used for this purpose.
    """

    def __call__(self, dataset: MIADataset) -> Iterable[BatchT]: ...


def raise_if_non_deterministic_dataloader(dataloader: Iterable[BatchT]) -> None:
    """
    Check if a dataloader appears to be non-deterministic.
    #TODO only works in the pytorch case for now. To work on non-pytorch, should see the dataloader_factory as input ?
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
