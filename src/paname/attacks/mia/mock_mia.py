from paname.attacks.mia.abstract_mia import AbstractMIA
from paname.io.dataset import Dataset

class MockMIA(AbstractMIA):
    
    def fit(self, dataset: Dataset):
        pass
    
    def predict(self, dataset: Dataset):
        return [0.5]*len(dataset)