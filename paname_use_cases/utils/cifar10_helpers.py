# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Shared helpers for CIFAR-10 image-classification use cases.

This module factorizes the data loading, subsetting, dataloader building and
fine-tuning logic shared by the CIFAR-10 torchvision use cases
(``cifar10_mobilenet.py`` and ``resnet18_cifar10_shadow.py``). The transform is
applied lazily via ``make_dataloader_builder_torch`` (or the preprocessed training
dataset) rather than baked into a cached dataset, keeping a single source of
truth for the image preprocessing.
"""

import functools
import logging
from collections import abc
from typing import cast

import torch.nn as nn
import torch.optim as optim
from torch import Generator
from torch.utils.data import DataLoader, Subset
from torch.utils.data import Dataset as TorchDataset
from torchvision import datasets, transforms

from paname.config import _CACHE_PATH
from paname.io.dataset import PanameDataset
from paname.io.torch import make_mia_dataset_torch
from paname.signal_extraction.model_wrappers.torch_classifier import TorchClassifierWrapper


logger = logging.getLogger(f"paname.{__name__}")

CIFAR10_NUM_CLASSES: int = 10

CIFAR10_TRANSFORM = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ]
)


class SizedTorchDataset(TorchDataset):
    def __len__(self) -> int: ...


class TorchPreprocessedDataset(SizedTorchDataset):
    """Apply a torchvision transform to a subset on access."""

    def __init__(self, dataset: SizedTorchDataset, transform: abc.Callable[[TorchDataset], TorchDataset]):
        self.dataset: SizedTorchDataset = dataset
        self.transform = transform

    def __getitem__(self, idx: int):
        x, y = self.dataset[idx]
        if self.transform:
            x = self.transform(x)
        return x, y

    def __len__(self) -> int:
        return len(self.dataset)


@functools.lru_cache(maxsize=1)
def load_cifar10_train_dataset(train: bool = False) -> TorchDataset:
    """Load (and cache) the raw CIFAR-10 training set, without preprocessing."""
    return datasets.CIFAR10(root=_CACHE_PATH / "data" / "cifar10", train=train, download=True, transform=None)


def build_member_subset(n_members) -> Subset:
    dataset = load_cifar10_train_dataset(train=True)
    return Subset(dataset, list(range(n_members)))


def build_torch_audit_dataset(n_members: int, n_non_members: int) -> PanameDataset:
    """First ``n_samples`` samples of ``dataset``, used as the audit set."""
    dataset = load_cifar10_train_dataset(train=True)
    subset_members = Subset(dataset, list(range(n_members)))
    subset_non_members = Subset(dataset, list(range(n_members, n_members + n_non_members)))
    return make_mia_dataset_torch(
        train_dataset=subset_members,
        test_dataset=subset_non_members,
    )


def build_torch_calibration_dataset(n_calibration: int) -> PanameDataset:
    """Samples right after the audit set, used for calibration."""
    dataset = load_cifar10_train_dataset(train=False)
    subset = Subset(dataset, list(range(n_calibration)))
    return make_mia_dataset_torch(train_dataset=subset)


def build_training_dataloader(
    n_members: int,
    batch_size: int,
    transform=CIFAR10_TRANSFORM,
    *,
    seed: int | None = None,
) -> DataLoader:
    """Dataloader over the member subset used to fine-tune the target model."""
    member_subset = cast(SizedTorchDataset, build_member_subset(n_members))
    preprocessed_dataset = TorchPreprocessedDataset(member_subset, transform)
    generator = Generator().manual_seed(seed) if seed is not None else None
    return DataLoader(preprocessed_dataset, batch_size=batch_size, shuffle=False, drop_last=False, generator=generator)


def train_model(
    model: nn.Module,
    dataloader: DataLoader,
    n_epochs: int,
    *,
    model_name: str,
) -> nn.Module:
    """Fine-tune ``model`` on ``dataloader`` with Adam and cross-entropy loss.

    The model is returned in evaluation mode after training.
    """
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.0001)

    iterator = range(n_epochs)
    model.train()
    for epoch in iterator:
        for step, (images, labels) in enumerate(dataloader):
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            if step % 10 == 0:
                logger.info("Epoch %s, Step %s, Loss %s", epoch, step, loss.item())
    model.eval()

    logger.info("%s fine-tuning complete.", model_name)
    return model


def make_classifier_wrapper(model: nn.Module) -> TorchClassifierWrapper:
    """Wrap ``model`` for MIA with a per-sample cross-entropy loss."""
    return TorchClassifierWrapper(model, criterion=nn.CrossEntropyLoss(reduction="none"))


__all__ = [
    "CIFAR10_NUM_CLASSES",
    "CIFAR10_TRANSFORM",
    "TorchPreprocessedDataset",
    "load_cifar10_train_dataset",
    "build_member_subset",
    "build_training_dataloader",
    "build_torch_audit_dataset",
    "build_torch_calibration_dataset",
    "train_model",
    "make_classifier_wrapper",
]
