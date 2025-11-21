from abc import ABC, abstractmethod
from typing import Any, Optional, Iterator, Tuple

from torch.utils.data import Dataset as TorchDataset


class Dataset(ABC):
    """Base dataset interface that supports iteration."""
    
    @abstractmethod
    def __len__(self) -> int:
        """Return the size of the dataset."""
        pass
    
    @abstractmethod
    def __getitem__(self, index: int) -> Tuple[Any, Optional[Any]]:
        """Get a single item (x, y) or just x if y is None."""
        pass
    
    def __iter__(self) -> Iterator[Tuple[Any, Optional[Any]]]:
        """Iterate over the dataset."""
        for i in range(len(self)):
            yield self[i]

        
class OnMemoryDataset(Dataset):
    def __init__(self, x, y=None) -> None:
        self.x = x
        self.y = y
        
        self._check_params()
        
    def __len__(self):
        return len(self.x)
        
    def _check_params(self):
        """ TODO other checks """
        if self.y is not None:
            assert len(self.x) == len(self.y)
                
    def __getitem__(self, index):
        #TODO should we return a tuple or a dict ?
        if self.y is not None:
            return (self.x[index], self.y[index])
        else:
            return (self.x[index]) 
    

class OnDiskDataset(Dataset, TorchDataset):
    def __init__(self) -> None:
        super().__init__()
