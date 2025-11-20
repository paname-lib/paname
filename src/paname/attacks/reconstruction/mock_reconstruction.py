import torch

from paname.metrics import ReconstructionMetrics
from paname.io.dataset import Dataset
from paname.estimator.base_estimator import WrappedTargetModel

class MockReconstructionAttack:
    
    def __init__(self):
        pass
    
    def predict(self, wrapped_target_model: WrappedTargetModel, dataset: Dataset):
        """ Mock Reconstruction attack yields half of training samples"""
        evens = list(range(0, len(dataset), 2))
        dataset_evens = torch.utils.data.Subset(dataset, evens)
        return dataset_evens
        