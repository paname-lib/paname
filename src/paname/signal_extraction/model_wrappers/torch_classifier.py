# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Signal extraction for PyTorch classifiers."""


import numpy as np
import torch

from paname.signal_extraction.model_wrappers.base import (
    LogitsModelWrapper,
    LossGradientModelWrapper,
    LossModelWrapper,
    TrueAndPredictedLabelModelWrapper,
)


TorchBatch = tuple[torch.Tensor, torch.Tensor]
TorchBatchLabels = np.ndarray
TorchBatchLoss = np.ndarray
TorchBatchLogits = np.ndarray
TorchBatchLossGradient = np.ndarray
TorchBatchLabels = np.ndarray


class TorchClassifierWrapper(
    LossModelWrapper[TorchBatch, TorchBatchLoss],
    LossGradientModelWrapper[TorchBatch, TorchBatchLossGradient],
    LogitsModelWrapper[TorchBatch, TorchBatchLogits],
    TrueAndPredictedLabelModelWrapper[TorchBatch, TorchBatchLabels],
):
    """Paname allowed methods on target models for PyTorch classifiers.

    Parameters
    ----------

    model : torch.nn.Module
        Target classifier.
    criterion : torch.nn.Module
        Loss function.
    """

    def __init__(self, model: torch.nn.Module, criterion: torch.nn.Module, device: str = "auto"):
        self.model = model
        self.model.eval()
        self.criterion = criterion

    @property
    def device(self):
        """Dynamically infer the device from the model's parameters."""
        return next(self.model.parameters()).device

    def get_true_labels(self, batch: TorchBatch) -> TorchBatchLabels:
        """Returns the true label included in the batch.

        Parameters
        ----------

        batch : tuple[Tensor, Tensor]
            Input samples.
            The first tensor contains the features; the second tensor contains the labels.

        Returns
        -------

        y : ndarray of shape (n_samples,)
            Ground truth labels of the batch.
        """
        _, y = batch
        return y.cpu().detach().numpy()

    def get_predicted_labels(self, batch: TorchBatch) -> TorchBatchLabels:
        x, _ = batch
        x = x.to(self.device)

        with torch.no_grad():
            predicted_labels = self.model(x).argmax(dim=-1)
        return predicted_labels.cpu().detach().numpy()

    def get_loss(self, batch: TorchBatch) -> TorchBatchLoss:
        """Compute the loss for each sample in the batch, returned as a 1D array.

        Parameters
        ----------

        batch : tuple[Tensor, Tensor]
            Input samples.
            The first tensor contains the features; the second tensor contains the labels.

        Returns
        -------

        batch_loss : ndarray of shape (n_samples,)
            Loss for each input sample.
        """
        x, y = batch
        x = x.to(self.device)
        y = y.to(self.device)
        with torch.no_grad():
            out = self.model(x)
            losses = self.criterion(out, y)
        return losses.cpu().detach().numpy()

    def get_logits(self, batch: TorchBatch) -> TorchBatchLogits:
        """Compute logits for each sample in the batch.

        Parameters
        ----------

        batch : tuple[Tensor, Tensor]
            Input samples.
            The first tensor contains the features; the second tensor contains the labels.
            Note that the labels are not used here.

        Returns
        -------

        batch_logits : ndarray of shape (n_samples, n_classes)
            Logits for each input sample.
        """
        x, _ = batch
        x = x.to(self.device)
        with torch.no_grad():
            out = self.model(x)
        return out.cpu().detach().numpy()

    def get_loss_gradient_wrt_last_layer(self, batch: TorchBatch) -> TorchBatchLossGradient:
        """Compute the gradient of the loss w.r.t. the last layer for each sample in the batch.

        The last layer should be an instance of ``torch.nn.Linear``.

        Parameters
        ----------

        batch : tuple[Tensor, Tensor]
            Input samples.
            The first tensor contains the features; the second tensor contains the labels.

        Returns
        -------

        batch_loss_gradient : ndarray of shape (n_samples, n_hidden + 1, n_classes)
            [Bias, weights]-concatenated loss gradients for each input sample.
        """
        x, y = batch
        x = x.to(self.device)
        y = y.to(self.device)

        last_layer_name = None
        last_layer = None
        for name, module in reversed(list(self.model.named_modules())):
            params = list(module.parameters(recurse=False))
            if any(p.requires_grad for p in params):  # Look for last trainable layer
                last_layer = module
                last_layer_name = name
                break
        assert isinstance(last_layer, torch.nn.Linear), "Expected last layer to be an instance of torch.nn.Linear"

        def compute_loss(params, buffers, x, y):
            x = x.unsqueeze(0)
            y = y.unsqueeze(0)
            out = torch.func.functional_call(self.model, (params, buffers), (x,))
            loss = self.criterion(out, y)
            return loss.sum()

        buffers = {k: v.detach() for k, v in self.model.named_buffers()}
        last_layer_params = {
            f"{last_layer_name}.{k}": v.clone().detach().requires_grad_(True)
            for k, v in last_layer.named_parameters(recurse=False)
        }

        ft_compute_grad = torch.func.grad(compute_loss)
        ft_compute_sample_grad = torch.func.vmap(ft_compute_grad, in_dims=(None, None, 0, 0))
        ft_per_sample_grads = ft_compute_sample_grad(last_layer_params, buffers, x, y)

        weights_grad = ft_per_sample_grads[f"{last_layer_name}.weight"]
        try:
            bias_grad = ft_per_sample_grads[f"{last_layer_name}.bias"]
            last_layer_gradients = torch.cat((bias_grad.unsqueeze(-1), weights_grad), dim=-1)
        except KeyError:
            last_layer_gradients = weights_grad

        return last_layer_gradients.cpu().detach().numpy()

    def get_predicted_labels(self, batch):
        """Computes labels for each sample in the batch.

        Parameters
        ----------

        batch : tuple[Tensor, Tensor]
            Input samples.
            The first tensor contains the features; the second tensor contains the labels.
            Note that the labels are not used here.

        Returns
        -------

        batch_labels : ndarray of shape (n_samples,)
            Labels for each input sample.
        """
        logits = self.get_logits(batch)
        return np.argmax(logits, axis=1)
