# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, Protocol

import datasets


@dataclass
class MIADataset:
    """Encapsulate a Huggingface dataset (arrow table) object. May be further extended later (other format, viewers)."""

    REQUIRED_COLUMN = "membership"
    _ds: datasets.Dataset

    def __post_init__(self):
        if not isinstance(self.huggingface_dataset, datasets.Dataset):
            raise TypeError("ds must be a datasets.Dataset")
        self._ensure_column()

    def _ensure_column(self) -> None:
        if self.REQUIRED_COLUMN not in self._ds.column_names:
            raise KeyError("Dataset has no 'membership' feature.")
        # TODO: type error if not a boolean

    @property
    def huggingface_dataset(self) -> datasets.Dataset:
        return self._ds

    # methods to behave like wrapped dataset
    def __len__(self):
        return len(self._ds)

    def __getitem__(self, item):
        return self._ds[item]


class DataloaderBuilder(Protocol):
    def __call__(self, dataset: MIADataset) -> Iterable[Any]: ...
