# SPDX-FileCopyrightText: 2026 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Classifier wrapper arithmetic on a tiny local linear layer."""

import numpy as np
import pytest
import torch

from paname.signal_extraction.model_wrappers.torch_classifier import TorchClassifierWrapper
from paname.typing import TorchBatch


@pytest.fixture(name="wrapper")
def fixture_wrapper() -> TorchClassifierWrapper:
    model = torch.nn.Linear(2, 2)
    with torch.no_grad():
        model.weight.copy_(torch.eye(2))
        model.bias.zero_()
    return TorchClassifierWrapper(model=model, criterion=torch.nn.CrossEntropyLoss(reduction="none"))


@pytest.fixture(name="batch")
def fixture_batch() -> TorchBatch:
    return torch.tensor([[2.0, 0.0], [0.0, 2.0], [1.0, 1.0]]), torch.tensor([0, 1, 0])


def test_get_loss(wrapper: TorchClassifierWrapper, batch: TorchBatch):
    expected = [np.log1p(np.exp(-2.0)), np.log1p(np.exp(-2.0)), np.log(2.0)]
    np.testing.assert_allclose(wrapper.get_loss(batch), expected, rtol=1e-6)


def test_get_logits(wrapper: TorchClassifierWrapper, batch: TorchBatch):
    np.testing.assert_array_equal(wrapper.get_logits(batch), [[2.0, 0.0], [0.0, 2.0], [1.0, 1.0]])


def test_last_layer_gradient_values_and_shape(wrapper: TorchClassifierWrapper, batch: TorchBatch):
    # For a linear softmax classifier: dL/dW = (p - one_hot(y)) outer x,
    # and dL/db = p - one_hot(y). Compute the oracle without autograd.
    x, labels = batch
    probabilities = np.array(
        [[1 / (1 + np.exp(-2)), 1 / (1 + np.exp(2))], [1 / (1 + np.exp(2)), 1 / (1 + np.exp(-2))], [0.5, 0.5]]
    )
    residuals = probabilities - np.eye(2)[labels.numpy()]
    features_with_bias = np.column_stack((np.ones(3), x.numpy()))
    expected = residuals[:, :, None] * features_with_bias[:, None, :]

    gradients = wrapper.get_loss_gradient_wrt_last_layer(batch)

    assert gradients.shape == (3, 2, 3)
    np.testing.assert_allclose(gradients, expected, rtol=1e-6)
