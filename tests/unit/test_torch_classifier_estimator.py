# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

import random
from collections.abc import Sequence

import numpy as np
import pytest
import torch
import torchvision

from paname.signal_extraction.model_wrappers.torch_classifier import TorchClassifierWrapper


TorchBatch = tuple[torch.Tensor, torch.Tensor]
TorchBatchLoss = Sequence[float]
TorchModel = torch.nn.Module

DEVICE = "cpu"


def set_seed(seed=1337):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)


def get_model_last_layer(model: TorchModel):
    last_layer = None
    for _, module in reversed(list(model.named_modules())):
        params = list(module.parameters(recurse=False))
        if any(p.requires_grad for p in params):  # Look for last trainable layer
            last_layer = module
            break
    if last_layer is None:
        raise ValueError("No trainable layer found in the model")
    return last_layer


def compute_last_layer_grads_using_autograd(
    model, x: torch.Tensor, y: torch.Tensor, criterion: torch.nn.Module | None = None
):

    if criterion is None:
        criterion = torch.nn.CrossEntropyLoss(reduction="none")

    last_layer = get_model_last_layer(model)

    model.zero_grad()
    out = model(x.unsqueeze(0))
    loss = criterion(out, y.unsqueeze(0))
    grads = torch.autograd.grad(loss, last_layer.parameters(), retain_graph=True)  # type: ignore
    return torch.cat((grads[1].unsqueeze(-1), grads[0]), dim=-1).detach().numpy()


@pytest.fixture(name="torch_model_wrapper")
def fixture_torch_model_wrapper():
    set_seed()
    original_torch_model = torchvision.models.resnet18()  # Initialized with random weights
    original_torch_model.to(DEVICE)
    loss_fn = torch.nn.CrossEntropyLoss(reduction="none")
    paname_model_wrapper_resnet18 = TorchClassifierWrapper(model=original_torch_model, criterion=loss_fn)
    return paname_model_wrapper_resnet18


@pytest.fixture(name="torch_batch")
def fixture_torch_batch():
    set_seed()
    x = torch.normal(mean=0, std=1, size=(8, 3, 64, 64))
    print(x.sum())
    y = torch.LongTensor([0, 0, 0, 0, 0, 0, 0, 0])
    return x, y


@pytest.fixture(name="torch_non_wrapped_model")
def fixture_torch_non_wrapped_model():
    set_seed()
    original_torch_model = torchvision.models.resnet18()
    original_torch_model.to(DEVICE).eval()
    return original_torch_model


def test_get_loss(torch_model_wrapper: TorchClassifierWrapper, torch_batch: TorchBatch):
    """
    Check constant behavior of get_loss function with the first batch of the tiny-imagenet-200 dataset
    """
    batch_loss = torch_model_wrapper.get_loss(torch_batch)
    assert pytest.approx(54.68, abs=0.1) == batch_loss.sum()
    assert len(batch_loss) == 8


def test_get_logits(torch_model_wrapper: TorchClassifierWrapper, torch_batch: TorchBatch):
    """
    Check constant behavior of get_logits function with the first batch of the tiny-imagenet-200 dataset
    """
    batch_logits = torch_model_wrapper.get_logits(torch_batch)
    assert pytest.approx(-53.6881065368, abs=0.001) == batch_logits.sum()
    assert len(batch_logits) == 8


def test_get_loss_gradient_wrt_last_layer_shape(torch_model_wrapper: TorchClassifierWrapper, torch_batch: TorchBatch):
    """
    Check shape of generated gradients with get_loss_gradient_wrt_last_layer function
    Current provided code for unit test only covers gradients computed wrt to a classifier's last layer
    """
    batch_loss_gradient = torch_model_wrapper.get_loss_gradient_wrt_last_layer(torch_batch)

    assert len(batch_loss_gradient) == torch_batch[0].shape[0], "Gradients first dimension should match the batch size"
    assert batch_loss_gradient.shape[1] == 1000 and batch_loss_gradient.shape[-1] == 513, (
        "Gradient dimensions do not match the last layer's dimensions"
    )


def test_get_loss_gradient_wrt_last_layer_values(
    torch_model_wrapper: TorchClassifierWrapper,
    torch_non_wrapped_model: torch.nn.Module,
    torch_batch: TorchBatch,
):
    """
    Check actual values of gradients computed with get_loss_gradient_wrt_last_layer function
    """

    batch_loss_gradient = torch_model_wrapper.get_loss_gradient_wrt_last_layer(torch_batch)
    x, y = torch_batch
    for i, (x_i, y_i) in enumerate(zip(x, y, strict=True)):
        ref_autograd_values = compute_last_layer_grads_using_autograd(torch_non_wrapped_model, x_i, y_i)
        assert np.allclose(batch_loss_gradient[i], ref_autograd_values, atol=1e-5), (
            f"Gradients computed on {i}-th sample do not match"
        )
