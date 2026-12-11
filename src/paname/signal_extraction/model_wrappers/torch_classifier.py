# SPDX-FileCopyrightText: 2026 PANAME Consortium (ANSSI, CNIL, Inria and PEReN)
#
# SPDX-License-Identifier: MIT

"""Signal extraction for PyTorch classifiers."""

import logging

import numpy as np
import torch

from paname.signal_extraction.model_wrappers.base import (
    AllParametersGradientModelWrapper,
    AllParametersGradientReconstructionErrorModelWrapper,
    ArraySignalBatch,
    InputShapeModelWrapper,
    LabelSignalBatch,
    LogitsModelWrapper,
    LossGradientModelWrapper,
    LossModelWrapper,
    ModelWrapperBase,
    ParameterModelWrapper,
    ScalarSignalBatch,
    TrueAndPredictedLabelModelWrapper,
)
from paname.typing import TorchBatch


logger = logging.getLogger(__name__)


class TorchClassifierWrapper(
    ModelWrapperBase,
    AllParametersGradientModelWrapper[TorchBatch],
    AllParametersGradientReconstructionErrorModelWrapper[TorchBatch],
    InputShapeModelWrapper[TorchBatch],
    LossModelWrapper[TorchBatch],
    LossGradientModelWrapper[TorchBatch],
    LogitsModelWrapper[TorchBatch],
    TrueAndPredictedLabelModelWrapper[TorchBatch],
    ParameterModelWrapper,
):
    """Paname allowed methods on target models for PyTorch classifiers.

    Parameters
    ----------

    model : torch.nn.Module
        Target classifier.
    criterion : torch.nn.Module
        Loss function.
    """

    def __init__(self, model: torch.nn.Module, criterion: torch.nn.Module) -> None:
        self.model = model
        self.model.eval()
        self.criterion = criterion

    @property
    def device(self):
        """Dynamically infer the device from the model's parameters."""
        return next(self.model.parameters()).device

    def get_true_labels(self, batch: TorchBatch) -> LabelSignalBatch:
        """Returns the true label included in the batch.

        Parameters
        ----------

        batch : TorchBatch
            Input samples.
            The first tensor contains the features; the second tensor contains the labels.

        Returns
        -------

        y : ScalarSignalBatch
            Ground truth labels of the batch.
        """
        _, y = batch
        y = y.to(self.device)
        return y.cpu().detach().numpy()

    def get_predicted_labels(self, batch: TorchBatch) -> LabelSignalBatch:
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
        x, _ = batch
        x = x.to(self.device)

        with torch.no_grad():
            predicted_labels = self.model(x).argmax(dim=-1)
        return predicted_labels.cpu().detach().numpy()

    def get_loss(self, batch: TorchBatch) -> ScalarSignalBatch:
        """Compute the loss for each sample in the batch, returned as a 1D array.

        Parameters
        ----------

        batch : TorchBatch
            Input samples.
            The first tensor contains the features; the second tensor contains the labels.

        Returns
        -------

        batch_loss : ScalarSignalBatch
            Loss for each input sample.
        """
        x, y = batch
        x, y = x.to(self.device), y.to(self.device)

        with torch.no_grad():
            out = self.model(x)
            # Handle cases where the user provided a 'mean' reduction criterion
            if getattr(self.criterion, "reduction", None) != "none":
                logger.warning(
                    "self.criterion used, but missing attribute 'reduction'. "
                    "Criterion modified to output sample-wise signal, as required by Paname."
                )
                # Most standard losses (CrossEntropy, MSE, etc) support functional version
                # If it's a standard class, we use the functional equivalent to force reduction='none'
                if isinstance(self.criterion, torch.nn.CrossEntropyLoss):
                    losses = torch.nn.functional.cross_entropy(out, y, reduction="none")
                elif isinstance(self.criterion, torch.nn.MSELoss):
                    losses = torch.nn.functional.mse_loss(out, y, reduction="none").mean(dim=-1)
                else:
                    # Fallback: This is slower but preserves compatibility with custom criteria
                    # if they don't support reduction='none'
                    losses = torch.stack(
                        [self.criterion(o.unsqueeze(0), label.unsqueeze(0)) for o, label in zip(out, y, strict=True)]
                    )
            else:
                losses = self.criterion(out, y)

        return losses.cpu().numpy()

    def get_logits(self, batch: TorchBatch) -> ArraySignalBatch:
        """Compute logits for each sample in the batch.

        Parameters
        ----------

        batch : TorchBatch
            Input samples.
            The first tensor contains the features; the second tensor contains the labels.
            Note that the labels are not used here.

        Returns
        -------

        batch_logits : ArraySignalBatch
            Logits for each input sample.
        """
        x, _ = batch
        x = x.to(self.device)
        with torch.no_grad():
            out = self.model(x)
        return out.cpu().detach().numpy()

    def get_loss_gradient_wrt_last_layer(self, batch: TorchBatch) -> ArraySignalBatch:
        """Compute the gradient of the loss w.r.t. the last layer for each sample in the batch.

        The last layer should be an instance of ``torch.nn.Linear``.

        Parameters
        ----------

        batch : TorchBatch
            Input samples.
            The first tensor contains the features; the second tensor contains the labels.

        Returns
        -------

        batch_loss_gradient : ArraySignalBatch, shape (n_samples, n_hidden + 1, n_classes)
            [Bias, weights]-concatenated loss gradients for each input sample.
        """
        x, y = batch
        x, y = x.to(self.device), y.to(self.device)

        # Find the last layer
        last_layer = None
        for _, module in reversed(list(self.model.named_modules())):
            if isinstance(module, torch.nn.Linear):
                last_layer = module
                break
        assert last_layer is not None

        # Hook to capture the input to the last layer (x_in)
        input_container = []

        def hook(_m, i, _o):
            input_container.append(i[0])

        handle = last_layer.register_forward_hook(hook)

        # Forward pass (only compute logits, but keep graph for autograd)
        # Note: We don't use no_grad here because we need the gradient wrt logits
        out = self.model(x)
        handle.remove()
        x_in = input_container[0]  # Shape: [Batch, Hidden]

        # Compute per-sample gradient of loss wrt logits (dL/dout)
        # We use 'none' to get per-sample loss, then backprop
        if getattr(self.criterion, "reduction", None) == "none":
            losses = self.criterion(out, y)
        else:
            # Re-implementing reduction='none' to get per-sample gradients
            losses = torch.nn.functional.cross_entropy(out, y, reduction="none")

        # grad of sum of per-sample losses wrt logits
        # gives the vectorized per-sample gradients
        grad_out = torch.autograd.grad(losses.sum(), out)[0]  # Shape: [Batch, Classes]

        # Analytical Per-Sample Gradients using batched matrix multiplication
        # grad_W = grad_out[Batch, Classes, 1] @ x_in[Batch, 1, Hidden]
        grad_w = torch.bmm(grad_out.unsqueeze(2), x_in.unsqueeze(1))

        if last_layer.bias is not None:
            grad_b = grad_out.unsqueeze(2)  # Bias grad is just the grad_out
            last_layer_gradients = torch.cat((grad_b, grad_w), dim=2)
        else:
            last_layer_gradients = grad_w

        # Note: Shape is [Batch, Classes, Hidden + 1]
        # If your base class strictly requires [Batch, Hidden + 1, Classes], add .transpose(1, 2)
        return last_layer_gradients.detach().cpu().numpy()

    def get_loss_gradient_wrt_all_params(self, batch: TorchBatch) -> ArraySignalBatch:
        """
        Compute the gradient of the loss w.r.t. all model parameters for each sample in the batch.

        Parameters
        ----------

        batch : TorchBatch
            Input samples.
            The first tensor contains the features; the second tensor contains the labels.

        Returns
        -------

        batch_loss_gradient : ArraySignalBatch, shape (n_samples, n_parameters)
            Concatenated loss gradients for each input sample.
        """
        x, y = batch
        x, y = x.to(self.device), y.to(self.device)
        out = self.model(x)

        # Compute per-sample gradient of loss wrt parameters
        losses = self._compute_loss_without_reduction(out, y)
        gradients = [
            torch.cat(
                [
                    grad.flatten()
                    for grad in torch.autograd.grad(
                        loss, tuple(self.model.parameters()), create_graph=True, retain_graph=True
                    )
                ]
            )
            for loss in losses
        ]

        # Stack the gradients and convert them to NumPy before returning
        stacked_gradients = torch.stack(gradients)
        return stacked_gradients.detach().cpu().numpy()

    def get_loss_gradient_reconstruction_error(  # type: ignore
        self,
        batch: TorchBatch,
        target_gradients: torch.Tensor,
        reconstruction_loss: torch.nn.Module,
        return_gradients: bool = False,
    ) -> float | tuple[float, ArraySignalBatch]:
        """
        Compute the specified reconstruction error function for the gradient of the loss w.r.t. all
        parameters.
        Optionally returns the gradient of this function w.r.t. input data.

        Parameters
        ----------

        batch : TorchBatch
            Input samples.
            The first tensor contains the features; the second tensor contains the labels.
        target_gradients : torch.Tensor
            Gradient of the loss w.r.t. all parameters for the true input samples.
        reconstruction_loss : torch.nn.Module
            Loss function for the predicted gradients.
        return_gradients : bool, default = False
            If True, the gradient of the reconstruction error w.r.t. the input samples is returned.

        Returns
        -------

        reconstruction_error : float
            Total difference between the computed gradients and the provided targets according
            to the provided error function.
        reconstruction_error_gradient : ArraySignalBatch (optional)
            Gradient of the reconstruction error w.r.t. the input samples.
        """
        x, y = batch
        x, y = x.to(self.device).requires_grad_(), y.to(self.device)
        target_gradients = target_gradients.to(self.device)
        out = self.model(x)

        # Compute per-sample gradient of loss wrt parameters
        losses = self._compute_loss_without_reduction(out, y)
        gradients = [
            torch.cat(
                [
                    grad.flatten()
                    for grad in torch.autograd.grad(
                        loss, tuple(self.model.parameters()), create_graph=True, retain_graph=True
                    )
                ]
            )
            for loss in losses
        ]
        stacked_gradients = torch.stack(gradients)

        reconstruction_error = reconstruction_loss(stacked_gradients, target_gradients)
        if not return_gradients:
            return reconstruction_error.data.item()

        reconstruction_error_gradient = torch.autograd.grad(reconstruction_error, x)[0]
        return reconstruction_error.data.item(), reconstruction_error_gradient.detach().cpu().numpy()

    def _compute_loss_without_reduction(self, predictions: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """
        Helper function to compute the loss without reduction.
        If the provided loss function implements reduction, the standard cross-entropy loss is used as a fallback.

        Parameters
        ----------

        predictions : torch.Tensor, shape=(n_samples,)
            Model outputs.
        labels : torch.Tensor, shape=(n_samples,)
            Target labels.

        Returns
        -------

        losses : torch.Tensor, shape=(n_samples,)
            Sample-wise loss.
        """
        if getattr(self.criterion, "reduction", None) == "none":
            losses = self.criterion(predictions, labels)
        else:
            # Re-implementing reduction='none' to get per-sample gradients
            losses = torch.nn.functional.cross_entropy(predictions, labels, reduction="none")
        return losses

    def get_parameters(self) -> ArraySignalBatch:
        """Returns all model parameters as a 1D array.

        Returns
        -------

        parameters : ArraySignalBatch, shape=(n_parameters,)
            Model parameters.
        """
        parameters = [param.detach().cpu().numpy().flatten() for param in self.model.parameters()]
        return np.concatenate(parameters)

    def get_input_shape(self, batch: TorchBatch) -> tuple[int, ...]:
        """Returns the shape of each input sample in a batch.

        Parameters
        ----------
        batch : TorchBatch
            Input samples.
            The first tensor contains the features; the second tensor contains the labels.

        Returns
        -------

        sample_shape : tuple[int, ...]
            Shape of each input sample (e.g. (3, 64, 64) for an RGB image).
        """
        x, _ = batch
        return tuple(x.shape[1:])
