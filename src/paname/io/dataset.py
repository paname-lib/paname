from abc import ABC

from torch.utils.data import Dataset as TorchDataset


class Dataset(ABC):
    def __init__(self) -> None:
        pass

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
        if self.y is not None:
            return (self.x[index], self.y[index])
        else:
            return self.x[index]
        
class OnDiskDataset(Dataset, TorchDataset):
    def __init__(self) -> None:
        super().__init__()
