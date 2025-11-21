from torch.utils.data import DataLoader

from paname.attacks.mia.abstract_mia import AbstractMIA


class MockMIA(AbstractMIA):

    def fit(self, dataloader: DataLoader):
        pass

    def predict(self, dataloader: DataLoader):
        return [0.5] * len(dataloader.dataset)
