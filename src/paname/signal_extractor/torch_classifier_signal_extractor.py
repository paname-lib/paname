# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT


import numpy as np
import torch

from paname.signal_extractor.base import LabelExtractor, LogitsEstimator, LossEstimator, LossGradientEstimator


TorchBatch = tuple[torch.Tensor, torch.Tensor]
TorchBatchLoss = np.ndarray
TorchBatchLogits = np.ndarray
TorchBatchLabels = np.ndarray
TorchBatchLossGradient = np.ndarray


class TorchClassifierSignalExtractor(
    LossEstimator[TorchBatch, TorchBatchLoss],
    LossGradientEstimator[TorchBatch, TorchBatchLossGradient],
    LogitsEstimator[TorchBatch, TorchBatchLogits],
    LabelExtractor[TorchBatch, TorchBatchLabels],
):
    def __init__(self, model: torch.nn.Module, criterion: torch.nn.Module):
        self.model = model
        self.model.eval()
        self.criterion = criterion
        # TODO no device for now

    def get_loss(self, batch: TorchBatch) -> TorchBatchLoss:
        """
        Standardized access to the loss

        :param batch: input batch made of features and labels
        :type batch: TorchBatch
        :return: loss (self.criterion) for each individual item (features) in the input batch
        :rtype: TorchBatchLoss
        """
        x, y = batch
        with torch.no_grad():
            out = self.model(x)
            losses = self.criterion(out, y)
        return losses.cpu().detach().numpy()

    def get_logits(self, batch: TorchBatch) -> TorchBatchLogits:
        """
        Standardized access to the logits

        :param batch: input batch made of features and labels
        :type batch: TorchBatch
        :return: logits of the model for each feature in the input batch
        :rtype: TorchBatchLogits
        """
        x, _ = batch
        with torch.no_grad():
            out = self.model(x)
        return out.cpu().detach().numpy()

    def get_labels(self, batch: TorchBatch) -> TorchBatchLabels:
        _, y = batch
        return y.cpu().detach().numpy()

    def get_loss_gradient_wrt_last_layer(self, batch: TorchBatch) -> TorchBatchLossGradient:
        """
        Standardized access to the model's last layer's gradient.
        Model's last layer should be an instance of torch.nn.Linear.

        :param batch: input batch made of features and labels
        :type batch: TorchBatch
        :return: [b,w] concatenated gradients of the model's last layer for each feature in the input batch
        :rtype: TorchBatchLossGradient
        """
        x, y = batch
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
