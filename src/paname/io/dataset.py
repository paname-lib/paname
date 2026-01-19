# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, List, Literal, Optional, Protocol, TypeVar, runtime_checkable

import datasets
from pydantic import BaseModel, ConfigDict, Field, model_validator


@dataclass
class MIADataset:
    """Encapsulate a Huggingface dataset (arrow table) object. May be further extended later (other format, viewers)."""

    REQUIRED_COLUMN = "membership"
    _ds: datasets.Dataset  # TODO handle also DatasetDict ?

    def __post_init__(self):
        self._ensure_column()

    def _ensure_column(self) -> None:
        if self.REQUIRED_COLUMN not in self._ds.column_names:
            raise KeyError("Dataset has no 'membership' feature.")
        # TODO: type error if not a boolean

    @property
    def fingerprint(self) -> str:
        return self._ds._fingerprint

    @property
    def huggingface_dataset(self) -> datasets.Dataset:
        return self._ds

    # methods to behave like wrapped dataset
    def __len__(self):
        return len(self._ds)

    def __getitem__(self, item):
        return self._ds[item]


class DatasetMetadata(BaseModel):
    """Immutable metadata about the dataset used for training."""

    # TODO add a name ?
    # TODO could be more robust leverating content
    fingerprint: str = Field(..., min_length=1, description="Dataset hash. (Default to huggingface fingerprint)")
    size: int = Field(..., gt=0, description="Dataset size")

    @classmethod
    def from_dataset(cls, dataset: MIADataset) -> "DatasetMetadata":
        """Factory to create metadata from a live dataset."""
        return cls(fingerprint=dataset.fingerprint, size=len(dataset))


BatchT = TypeVar("BatchT", covariant=True)


class DataloaderBuilder(Protocol[BatchT]):
    def __call__(self, dataset: MIADataset) -> Iterable[BatchT]: ...
