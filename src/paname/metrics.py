#from pydantic.dataclasses import dataclass

from sklearn.metrics import roc_curve, roc_auc_score, accuracy_score
import numpy as np


from paname.io.dataset import Dataset

class Metrics:
    def __init__(self) -> None:
        pass

class MIAMetrics(Metrics):
    
    def __init__(self, membership_label, membership_score, threshold=None) -> None:
        self.membership_label = membership_label
        self.membership_score = membership_score
        self.threshold = threshold
        
        self._compute_metrics(membership_label, membership_score)
        

    def _compute_metrics(self, membership_label: list[bool], membership_score: list[float]) -> None:
        
        #TDOO perform checks in external function ?
        assert len(membership_label) == len(membership_score)
        
        self.auc = roc_auc_score(membership_label, membership_score)
        fpr, tpr, _ = roc_curve(membership_label, membership_score)
        self.tpr_at_1_percent_fpr = float((tpr[fpr>0.01])[0])
        
        if self.threshold is not None:
            self.acc = accuracy_score(membership_label, membership_score>self.threshold)
            
    def __str__(self) -> str:
        return str({
                "auc": self.auc, 
                "tpr@1_percent_FPR": self.tpr_at_1_percent_fpr
            })
            
        

class ReconstructionMetrics():
    
    def __init__(self, subset_training_sample: Dataset, reconstructed_samples: Dataset) -> None:
        
        self.subset_training_sample = subset_training_sample
        self.reconstructed_samples = reconstructed_samples
        
        self._compute_metrics(subset_training_sample, reconstructed_samples)
    
    def _compute_metrics(self, subset_training_sample, reconstructed_samples):
        """ For now only perfect reconstruction"""
        self.proportion_reconstructed = np.mean([x in subset_training_sample for x in reconstructed_samples])
        
    