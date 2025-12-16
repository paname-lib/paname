# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

from collections.abc import Iterable
from typing import Protocol, TypeVar

import datasets


class MIADataset:
    """Encapsulate a Huggingface dataset (arrow table) object. May be further extended later (other format, viewers)."""

    REQUIRED_COLUMN = "membership"

    def __init__(self, ds: datasets.Dataset):
        if not isinstance(ds, datasets.Dataset):
            raise TypeError("ds must be a datasets.Dataset")
        self._ds = ds
        self._ensure_column()

    def _ensure_column(self) -> None:
        if self.REQUIRED_COLUMN not in self._ds.column_names:
            raise KeyError("Dataset has no 'membership' feature.")
        # TODO: type error if not a boolean

    @property
    def dataset(self) -> datasets.Dataset:
        return self._ds

    # methods to behave like wrapped dataset
    def __len__(self):
        return len(self._ds)

    def __getitem__(self, item):
        return self._ds[item]

    def select(self, indices: Iterable[int]) -> "MIADataset":
        return MIADataset(self._ds.select(indices))


BatchT = TypeVar("BatchT", covariant=True)


class DataloaderBuilder(Protocol[BatchT]):
    def __call__(self, dataset: MIADataset) -> Iterable[BatchT]: ...
