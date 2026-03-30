# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Signal extraction for PyTorch classifiers."""

from typing import Callable, Optional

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

    def __init__(self, model: torch.nn.Module, criterion: torch.nn.Module):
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

    def get_gradient_estimate_wrt_input(
        self,
        batch,  # Probably more relevant to consider the input alone
        x_boundary,
        phi: Callable,
        num_evals: int,
        norm: str | int | float,
        gamma: float = 1.0,
        delta: Optional[float] = None,
        use_baseline: bool = True,
        clip_min: Optional[float] = None,
        clip_max: Optional[float] = None,
    ):

        # TODO: Check arguments coherence and parse norm (convert to str in ['l2','linf'])
        # Maybe add an individual gradient_estimate class with several estimation algos
        # rather than implement the funct individually inside the wrappers ?
        # TODO: extend the function to discrete inputs eg. text inputs
        # TODO: extend the function to cover other input types (eg. np arrays)

        """Computes a gradient estimation wrt to each sample in the batch using the Monte Carlo estimate
        as adopted in the paper arxiv:1904.02144

        Parameters
        ----------

        batch : tuple[Tensor, Tensor]
            Input samples.
            The first tensor contains the features; the second tensor contains the labels.
            Note that the labels are not used here.
        Returns
        -------
        gradient_estimate : dictionnary with raw gradient estimate, l2 direction, linf direction and number
        of queries (useful for the MIA attack).

        """
        # Create a specific object that represents gradient estimations that are returned?
        # Return only raw gradients and seperate grad directions from the main class estimator ??
        x_orig, y = batch

        device = x_boundary.device  # TODO replace by self.device once wrapper manages devices
        dtype = x_boundary.dtype
        N = x_boundary.shape[0]  # batch size
        feature_shape = x_boundary.shape[1:]  # (C, H, W) if images
        d = x_boundary[0].numel()

        if delta is not None:
            delta_n = torch.full((N,), float(delta), dtype=dtype, device=device)

        dist_n = lp_distance(x_boundary, x_orig, norm, batched=True).to(dtype)  # type: ignore

        if norm in ["l2", 2]:
            # delta_n = np.sqrt(d) * theta * dist_post_update : theta = gamma * d^(-q-1), q = 1- 1/p
            delta_n = 10.0 * gamma * dist_n / d
        elif norm in ["linf", np.inf]:
            delta_n = gamma * dist_n / d

        # Sample #num_evals unit vectors per sample (B samples)
        U_flat = torch.randn(N * num_evals, d, device=device, dtype=dtype)
        u_norms = torch.linalg.norm(U_flat, dim=1, keepdim=True)
        U_flat = U_flat / (u_norms + 1e-12)
        U = U_flat.reshape(N, num_evals, d)

        x_flat = x_boundary.reshape(N, 1, d)
        delta_exp = delta_n.reshape(N, 1, 1)  # type: ignore
        X_flat = x_flat + delta_exp * U
        X_batch = X_flat.reshape(N * num_evals, *feature_shape)  # (N*B, C, H, W) if images

        if clip_min is not None or clip_max is not None:
            X_batch = torch.clamp(X_batch, clip_min, clip_max)

        decisions = phi(X_batch)
        decisions = decisions.float().reshape(N, num_evals)

        if use_baseline:
            phi_tield = decisions.mean(dim=1, keepdim=True)
            weights = decisions - phi_tield
            raw_flat = (weights.unsqueeze(-1) * U).sum(dim=1) / (num_evals - 1)
        else:
            raw_flat = (decisions.unsqueeze(-1) * U).sum(dim=1) / num_evals

        raw = raw_flat.reshape(N, *feature_shape)

        raw_norms = torch.linalg.norm(raw_flat, dim=1, keepdim=True)
        safe_norms = raw_norms.clamp(min=1e-12)

        # SHould we compute directions inside the class or inside the attack funct instead and only return the raw norm?
        direction_l2 = (raw_flat / safe_norms).reshape(N, *feature_shape)

        direction_linf = torch.sign(raw)
        return (raw_norms, direction_l2, direction_linf)
