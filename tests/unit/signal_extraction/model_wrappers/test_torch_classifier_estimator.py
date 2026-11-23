# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

import random

import numpy as np
import pytest
import torch
import torchvision

from paname.signal_extraction.model_wrappers.torch_classifier import TorchClassifierWrapper
from paname.typing import TorchBatch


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


def compute_all_grads_using_autograd(
    model, x: torch.Tensor, y: torch.Tensor, criterion: torch.nn.Module | None = None, return_numpy: bool = True
):
    if criterion is None:
        criterion = torch.nn.CrossEntropyLoss(reduction="none")

    model.zero_grad()
    out = model(x.unsqueeze(0))
    loss = criterion(out, y.unsqueeze(0))
    grads = torch.autograd.grad(loss, model.parameters(), create_graph=True, retain_graph=True)
    concatenated_grads = torch.cat([grad.flatten() for grad in grads])
    if return_numpy:
        return concatenated_grads.detach().numpy()
    return concatenated_grads


NUM_PARAMETERS = 11689512  # number of parameters of the ResNet18 instantiated below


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


def test_get_loss_gradient_wrt_all_parameters_shape(
    torch_model_wrapper: TorchClassifierWrapper, torch_batch: TorchBatch
):
    """
    Check shape of gradients returned by get_loss_gradient_wrt_all_params.
    """
    batch_loss_gradient = torch_model_wrapper.get_loss_gradient_wrt_all_params(torch_batch)

    assert len(batch_loss_gradient) == torch_batch[0].shape[0], "Gradient's first dimension should match the batch size"
    assert batch_loss_gradient.shape[1] == NUM_PARAMETERS, "Gradient dimension does not match the number of parameters"


def test_get_loss_gradient_wrt_all_parameters_values(
    torch_model_wrapper: TorchClassifierWrapper, torch_non_wrapped_model: torch.nn.Module, torch_batch: TorchBatch
):
    """
    Check actual values of gradients computed with get_loss_gradient_wrt_all_params.
    """
    batch_loss_gradient = torch_model_wrapper.get_loss_gradient_wrt_all_params(torch_batch)
    x, y = torch_batch
    for i, (x_i, y_i) in enumerate(zip(x, y, strict=True)):
        ref_autograd_values = compute_all_grads_using_autograd(torch_non_wrapped_model, x_i, y_i)
        assert np.allclose(batch_loss_gradient[i], ref_autograd_values, atol=1e-5), (
            f"Gradients do not match for the {i}-th sample"
        )


def test_get_loss_gradient_reconstruction_error(
    torch_model_wrapper: TorchClassifierWrapper, torch_non_wrapped_model: torch.nn.Module, torch_batch: TorchBatch
):
    """
    Check the value of the gradient reconstruction error returned by get_loss_gradient_reconstruction_error.
    """
    x, y = torch_batch
    target_gradients = torch.zeros(x.shape[0], NUM_PARAMETERS)
    error = torch_model_wrapper.get_loss_gradient_reconstruction_error(
        torch_batch, target_gradients, torch.nn.MSELoss(), return_gradients=False
    )
    assert isinstance(error, float)
    true_error = 0
    for x_i, y_i in zip(x, y, strict=True):
        x_i = x_i.requires_grad_()
        true_gradient = compute_all_grads_using_autograd(torch_non_wrapped_model, x_i, y_i)
        true_error += (true_gradient**2).mean()
    true_error /= x.shape[0]
    assert np.allclose(error, true_error, atol=1e-5), "Incorrect reconstruction error"


def test_get_loss_gradient_reconstruction_error_gradient_shape(
    torch_model_wrapper: TorchClassifierWrapper, torch_non_wrapped_model: torch.nn.Module, torch_batch: TorchBatch
):
    """
    Check the shape of the reconstruction error gradients returned by get_loss_gradient_reconstruction_error.
    """
    x, y = torch_batch
    target_gradients = torch.zeros(x.shape[0], NUM_PARAMETERS)
    error_result = torch_model_wrapper.get_loss_gradient_reconstruction_error(
        torch_batch, target_gradients, torch.nn.MSELoss(), return_gradients=True
    )
    assert isinstance(error_result, tuple)
    _, error_gradients = error_result
    assert error_gradients.shape == x.shape, "Reconstruction error gradient has the wrong shape"


def test_get_loss_gradient_reconstruction_error_gradient_values(
    torch_model_wrapper: TorchClassifierWrapper, torch_non_wrapped_model: torch.nn.Module, torch_batch: TorchBatch
):
    """
    Check the values of the reconstruction error gradients returned by get_loss_gradient_reconstruction_error.
    """
    x, y = torch_batch
    target_gradients = torch.zeros(x.shape[0], NUM_PARAMETERS)
    error_result = torch_model_wrapper.get_loss_gradient_reconstruction_error(
        torch_batch, target_gradients, torch.nn.MSELoss(), return_gradients=True
    )
    assert isinstance(error_result, tuple)
    _, error_gradients = error_result
    for i, (x_i, y_i) in enumerate(zip(x, y, strict=True)):
        true_gradient = compute_all_grads_using_autograd(torch_non_wrapped_model, x_i, y_i, return_numpy=False)
        true_error = (true_gradient**2).mean() / x.shape[0]
        true_error_gradient = torch.autograd.grad(true_error, x_i)[0].detach().numpy()
        assert np.allclose(error_gradients[i], true_error_gradient, rtol=1e-3, atol=1e-10), (
            f"Reconstruction error gradients do not match for the {i}-th sample"
        )


def test_get_parameters_shape(torch_model_wrapper: TorchClassifierWrapper):
    """
    Check the shape of the model parameters returned by get_parameters.
    """
    parameters = torch_model_wrapper.get_parameters()
    assert parameters.shape == (NUM_PARAMETERS,), "Parameter array has the wrong shape"


def test_get_parameters_values(torch_model_wrapper: TorchClassifierWrapper, torch_non_wrapped_model: torch.nn.Module):
    """
    Check the values of the model parameters returned by get_parameters.
    """
    parameters = torch_model_wrapper.get_parameters()
    true_parameters = torch.cat([param.flatten() for param in torch_non_wrapped_model.parameters()]).detach().numpy()
    assert np.allclose(parameters, true_parameters, atol=1e-5), "Parameter values do not match"


def test_get_input_shape(torch_model_wrapper: TorchClassifierWrapper, torch_batch: TorchBatch):
    """
    Check the input shape returned by get_input_shape.
    """
    x, y = torch_batch
    # Multi-dimensional samples: each sample has shape (3, 64, 64)
    assert torch_model_wrapper.get_input_shape(torch_batch) == (3, 64, 64)
    # Flattened samples: each sample has shape (12288,)
    assert torch_model_wrapper.get_input_shape((x.reshape(x.shape[0], -1), y)) == (12288,)
