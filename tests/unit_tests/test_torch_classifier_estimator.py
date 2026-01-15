# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

import random
from collections.abc import Sequence

import numpy as np
import pytest
import torch
import torchvision

from paname.estimator.torch_classifier_wrapper import TorchClassifierWrapper


TorchBatchLoss = Sequence[float]


DEVICE = "cpu"


def set_seed(seed=1337):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)


@pytest.fixture(name="torch_signal_estimator")
def fixture_torch_signal_estimator():
    set_seed()
    original_torch_model = torchvision.models.resnet18()  # Initialized with random weights
    original_torch_model.to(DEVICE)
    loss_fn = torch.nn.CrossEntropyLoss(reduction="none")
    paname_loss_estimator_resnet18 = TorchClassifierWrapper(model=original_torch_model, criterion=loss_fn)
    return paname_loss_estimator_resnet18


@pytest.fixture(name="torch_batch")
def fixture_torch_batch():
    set_seed()
    x = torch.normal(mean=0, std=1, size=(8, 3, 64, 64))
    print(x.sum())
    y = torch.LongTensor([0, 0, 0, 0, 0, 0, 0, 0])
    return x, y


def test_get_loss(torch_signal_estimator, torch_batch):
    """
    Check constant behavior of get_loss function with the first batch of the tiny-imagenet-200 dataset
    """
    batch_loss = torch_signal_estimator.get_loss(torch_batch)
    assert pytest.approx(54.68, abs=0.1) == batch_loss.sum()
    assert len(batch_loss) == 8


def test_get_logits(torch_signal_estimator, torch_batch):
    """
    Check constant behavior of get_logits function with the first batch of the tiny-imagenet-200 dataset
    """
    batch_logits = torch_signal_estimator.get_logits(torch_batch)
    assert pytest.approx(-53.6881065368, abs=0.001) == batch_logits.sum()
    assert len(batch_logits) == 8


def test_get_prediction(torch_signal_estimator, torch_batch):
    """
    Check constant behavior of get_prediction function with the first batch of the tiny-imagenet-200 dataset
    """
    batch_predictions = torch_signal_estimator.get_predictions(torch_batch)
    print(batch_predictions)
    print(batch_predictions.sum())
    assert 4352 == batch_predictions.sum()
    assert len(batch_predictions) == 8


# TODO do we have to test the types of torch_signal_estimator.get_loss(batch) ??
