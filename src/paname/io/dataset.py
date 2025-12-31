# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol, TypeVar
from typing import TypedDict, Any, List, Optional
import torch

import datasets


@dataclass
class MIADataset:
    """Encapsulate a Huggingface dataset (arrow table) object. May be further extended later (other format, viewers)."""

    REQUIRED_COLUMN = "membership"
    ds: datasets.Dataset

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
    def __call__(self, dataset: MIADataset) -> Iterable[BatchT]: ...


class RichBatch(TypedDict):
    # What the model sees before inference (e.g., input_ids or normalized tensors)
    model_inputs: Any 
    # For the Perturber (e.g., raw strings or PIL images). Can happen in Neighborhood attack, RAMIA
    raw_data: List[Any] 
    # Track original indices
    indices: torch.Tensor