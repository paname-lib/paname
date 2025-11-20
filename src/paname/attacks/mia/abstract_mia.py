from paname.metrics import MIAMetrics
from paname.io.dataset import Dataset

class AbstractMIA:
    
    def __init__(self, target_model):
        self._is_fitted = False
        self.target_model = target_model
    
    def fit(self, dataset: Dataset):
        raise NotImplementedError
    
    def predict(self, dataset: Dataset):
        raise NotImplementedError
    
    def score(self, dataset: Dataset, memberhsip_label: list[bool]):
        membership_score = self.predict(dataset)
        
        # Compute metrics
        metrics = MIAMetrics(memberhsip_label, membership_score)
        return metrics
        
        
        
    
    