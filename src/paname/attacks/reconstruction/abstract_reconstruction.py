from paname.metrics import ReconstructionMetrics
from paname.io.dataset import Dataset

class AbstractReconstructionAttack:
    
    def __init__(self):
        self._is_fitted = False
    
    def predict(self, dataset: Dataset):
        raise NotImplementedError
    
    def score(self, dataset: Dataset):
        reconstructions = self.predict(dataset)
        
        # Compute metrics
        metrics = ReconstructionMetrics(dataset, reconstructions)
        return metrics
        
        
    
    