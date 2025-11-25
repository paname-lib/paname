import numpy as np
import torch
import torch.nn as nn

from paname.estimator.base_estimator import WrappedTargetModel
from paname.estimator.modelaccess_mixins import ClosedWeightsModelMixin


class PyTorchVisionEstimator(WrappedTargetModel, ClosedWeightsModelMixin):
    def __init__(self, model, preprocessing=None, loss_fn=None):
        self.model = model
        self.loss_fn = loss_fn if loss_fn is not None else nn.CrossEntropyLoss(reduction="none")
        self.device = next(model.parameters()).device
        self.preprocessing = preprocessing

    def _transform(self, X, y=None):
        if self.preprocessing is not None:
            return self.preprocessing(X, y)
        else:
            return X, y

    def _get_outputs(self, X) -> torch.Tensor:
        self.model.eval()
        with torch.no_grad():
            if isinstance(X, list):
                X = torch.stack(X)
            X = X.to(self.device)
            outputs = self.model(X)
            return outputs

    def get_loss(self, x, y=None) -> list[float]:

        outputs = self._get_outputs(x)
        if isinstance(y, list):
            y = torch.tensor(y)

        if y is not None:
            y = y.to(self.device)

        losses = self.loss_fn(outputs, y)
        return losses.cpu().numpy()

    def get_logits(self, X) -> np.ndarray:
        X, _ = self._transform(X, None)
        outputs = self._get_outputs(X)
        return outputs.detach().cpu().numpy()

    def get_proba(self, X) -> np.ndarray:
        X, _ = self._transform(X, None)
        outputs = self.get_logits(X)
        return torch.softmax(outputs, dim=1).detach().cpu().numpy()
