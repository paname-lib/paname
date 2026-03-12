from typing import Any, Sequence

import numpy as np
from torch.utils.data import DataLoader

from paname.io.dataset import MIADataset
from paname.signal_extraction.estimators.base import LossEstimator


ScikitBatch = tuple[np.ndarray, np.ndarray]
BatchLoss = Sequence[float]


class ScikitRegressor(LossEstimator[ScikitBatch, BatchLoss]):
    def __init__(self, model):
        self.model = model

    def get_loss(self, batch: ScikitBatch) -> BatchLoss:
        """Assumes a batch is consistent with an iteration yield of the associated dataloader.
        User choose what is loss."""

        x, y = batch
        y_hat = self.model.predict(x)
        return (y - y_hat) ** 2


#### Classification


class ScikitClassifier(LossEstimator[ScikitBatch, BatchLoss]):

    def __init__(self, model):
        self.model = model

    def get_loss(self, batch: ScikitBatch) -> BatchLoss:
        """Per-sample negative log-likelihood of true labels"""
        x, y = batch
        proba = self.model.predict_proba(x)
        eps = 1e-12
        true_class_proba = proba[np.arange(len(y)), y.astype(int)]
        return -np.log(np.clip(true_class_proba, eps, None))
