# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

from abc import ABC, abstractmethod
from collections.abc import Iterator
from typing import Any, Literal

from torch.utils.data import Dataset as TorchDataset


MODALITY = Literal["tabular", "image", "text", "unknown"]


class Dataset(TorchDataset, ABC):
    """Will we want to handle other types of datasets ?"""

    @property
    @abstractmethod
    def modality(self) -> MODALITY:
        raise NotImplementedError

    @abstractmethod
    def __len__(self) -> int:
        raise NotImplementedError

    def __iter__(self) -> Iterator[tuple[Any, Any | None]]:
        for i in range(len(self)):
            yield self[i]


class OnMemoryDataset(Dataset):
    """Typically a numpy array (X,y)"""

    def __init__(self, x: Any, y: Any = None, modality: MODALITY = "unknown") -> None:
        self.x = x
        self.y = y
        self._modality: MODALITY = modality
        self._check_params()

    @property
    def modality(self) -> MODALITY:
        if self._modality is None:
            return "unknown"
        return self._modality

    def __getitem__(self, index):
        # TODO should we return a tuple or a dict ?
        if self.y is not None:
            return (self.x[index], self.y[index])
        else:
            return self.x[index], None

    def _check_params(self):
        """TODO other checks"""
        if self.y is not None:
            assert len(self.x) == len(self.y)

    def __len__(self) -> int:
        return len(self.x)


class OnDiskDataset(Dataset, TorchDataset):
    def __init__(self) -> None:
        super().__init__()
