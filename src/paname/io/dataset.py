from abc import ABC, abstractmethod
from typing import Any, Iterator, Literal, Optional, Tuple

from torch.utils.data import Dataset as TorchDataset


class Dataset(ABC):
    """TODO is this directly a pytorch dataset ?"""

    @property
    @abstractmethod
    def modality(self) -> Literal["tabular", "image", "text"]:
        raise NotImplementedError

    @abstractmethod
    def __len__(self) -> int:
        raise NotImplementedError

    @abstractmethod
    def __getitem__(self, index: int) -> Tuple[Any, Optional[Any]]:
        pass

    def __iter__(self) -> Iterator[Tuple[Any, Optional[Any]]]:
        for i in range(len(self)):
            yield self[i]


class OnMemoryDataset(Dataset):
    """Typically a numpy array (X,y)"""

    def __init__(self, x, y=None, modality: Literal["tabular", "image", "text"] | None = None) -> None:
        self.x = x
        self.y = y
        self._modality = modality
        self._check_params()

    @property
    def modality(self) -> Literal["tabular", "image", "text"]:
        return self._modality

    def __len__(self):
        return len(self.x)

    def __getitem__(self, index):
        # TODO should we return a tuple or a dict ?
        if self.y is not None:
            return (self.x[index], self.y[index])
        else:
            return self.x[index]

    def _check_params(self):
        """TODO other checks"""
        if self.y is not None:
            assert len(self.x) == len(self.y)


class OnDiskDataset(Dataset, TorchDataset):
    def __init__(self) -> None:
        super().__init__()
