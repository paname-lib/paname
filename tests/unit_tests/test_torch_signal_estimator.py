# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

import random
from collections.abc import Sequence

import numpy as np
import pytest
import torch
import torchvision
import torchvision.datasets as ds
import torchvision.transforms as tf

from paname.estimator.torch_signal_estimator import TorchSignalEstimator


TorchBatchLoss = Sequence[float]


torch.manual_seed(0)
np.random.seed(0)
random.seed(0)


DEVICE = "cpu"


@pytest.fixture(name="torch_signal_estimator")
def fixture_torch_signal_estimator():
    original_torch_model = torchvision.models.resnet18()
    original_torch_model.eval()
    original_torch_model.to(DEVICE)
    loss_fn = torch.nn.CrossEntropyLoss(reduction="none")
    paname_loss_estimator_resnet18 = TorchSignalEstimator(model=original_torch_model, criterion=loss_fn)
    return paname_loss_estimator_resnet18


@pytest.fixture(name="torch_batch")
def fixture_torch_dataloader_tinyimagenet():

    transform_mean = np.array([0.485, 0.456, 0.406])
    transform_std = np.array([0.229, 0.224, 0.225])

    train_transform = tf.Compose(
        [
            tf.ToTensor(),
            tf.Normalize(mean=transform_mean, std=transform_std),
        ]
    )

    train_set = ds.ImageFolder(root="/datasets/tiny-imagenet-200/train", transform=train_transform)
    train_loader = torch.utils.data.DataLoader(train_set, batch_size=8, shuffle=False)
    batch = next(iter(train_loader))
    return batch


def test_get_loss(torch_signal_estimator, torch_batch):
    """
    Check constant behavior of get_loss function with the first batch of the tiny-imagenet-200 dataset
    """
    batch_loss = torch_signal_estimator.get_loss(torch_batch)
    assert pytest.approx(batch_loss.sum()) == 53.624615
    assert len(batch_loss) == 8


def test_get_logits(torch_signal_estimator, torch_batch):
    """
    Check constant behavior of get_logits function with the first batch of the tiny-imagenet-200 dataset
    """
    batch_logits = torch_signal_estimator.get_logits(torch_batch)
    assert pytest.approx(batch_logits.sum()) == -420.2785
    assert len(batch_logits) == 8


# TODO do we have to test the types of torch_signal_estimator.get_loss(batch) ??
