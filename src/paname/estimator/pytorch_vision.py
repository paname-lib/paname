import torch
import torch.nn as nn

from paname.estimator.base_estimator import WrappedTargetModel
from paname.estimator.modelaccess_mixins import ClosedWeightsModelMixin


class PyTorchVisionEstimator(WrappedTargetModel, ClosedWeightsModelMixin):
    def __init__(self, model, loss_fn=None):
        self.model = model
        self.loss_fn = loss_fn if loss_fn is not None else nn.CrossEntropyLoss(reduction="none")
        self.device = next(model.parameters()).device

    def get_loss(self, X, y=None):
        """Compute loss for input images and labels."""
        self.model.eval()
        with torch.no_grad():
            # Handle both single tensor and list of tensors
            if isinstance(X, list):
                X = torch.stack(X)
            if isinstance(y, list):
                y = torch.tensor(y)

            X = X.to(self.device)
            y = y.to(self.device)

            outputs = self.model(X)
            losses = self.loss_fn(outputs, y)
            return losses.cpu().numpy()


    def get_logits(self, X, y=None) -> list[float]:
        self.model.eval()
        with torch.no_grad():
            if isinstance(X, list):
                X = torch.stack(X)
            if isinstance(y, list):
                y = torch.tensor(y)

            X = X.to(self.device)
            y = y.to(self.device)

            outputs = self.model(X)
            return outputs.detach().cpu().numpy()

    def get_proba(self, X, y=None) -> list[float]:
        self.model.eval()
        with torch.no_grad():
            if isinstance(X, list):
                X = torch.stack(X)
            if isinstance(y, list):
                y = torch.tensor(y)

            X = X.to(self.device)
            y = y.to(self.device)
            outputs = self.model(X)
            return torch.softmax(outputs, dim=1).detach().cpu().numpy()