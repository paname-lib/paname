# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""
To run :
uv run python scripts/run_mia.py run-mia --use-case-name RESNET18_CIFAR10_SHADOW --mias Loss LiRA RMIA
"""

# TODO: better data split handling between the different phases (train, shadow train and audit)
# TODO: refactor with cifar10_mobilnet.py to extract out helper functions
# TODO: change underlying model to Wide_ResNet50_2
# TODO: increase data... use cifar test set as well? maybe at least to test accuracy of main model and shadow models.

import functools
import logging
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torch.utils.data import Dataset as TorchDataset
from torchvision import datasets, transforms
from torchvision.models import resnet18, ResNet18_Weights
from torchvision.models.resnet import ResNet
from tqdm import tqdm

from paname.io.dataset import MIADataset
from paname.config import _CACHE_PATH
from paname.io.torch import make_dataloader_torch, make_mia_dataset_torch
from paname.signal_extraction.model_wrappers.torch_classifier import (
    TorchClassifierWrapper,
)
from paname.extraction_techniques.mia.shadow_models.base import ResamplingDetails
from paname.extraction_techniques.mia.shadow_models.local_model import (
    LocalModelShadowModelPool,
)
from paname.utils.resampling import indices_to_mask, resampling_indices_strict_half
from paname.use_case import PanameUseCase

logger = logging.getLogger(name="paname")
torch.manual_seed(4)
np.random.seed(4)

_DATASET_NAME = "cifar10"
_MODEL_NAME = "resnet18"
TEST_MODE = True
_N_EPOCHS = 5
_N_SAMPLES = 2000
_N_SHADOW_MODELS = 32

# first half of the samples will be used as members. second half are designated non-members
_N_MEMBERS = _N_SAMPLES // 2

_TRAIN_BATCH_SIZE = 32
_AUDIT_BATCH_SIZE = 32
_CLASSIFIER_HIDDEN_UNITS = 64 if TEST_MODE else 512
_CLASSIFIER_HIDDEN_LAYERS = 2

_IMAGE_TRANSFORM = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ]
)


class _TorchPreprocessedDataset(TorchDataset):
    """Apply a torchvision transform to a subset on access."""

    def __init__(self, dataset, transform):
        self.dataset = dataset
        self.transform = transform

    def __getitem__(self, idx):
        x, y = self.dataset[idx]
        if self.transform:
            x = self.transform(x)
        return x, y

    def __len__(self):
        return len(self.dataset)


@functools.lru_cache(maxsize=1)
def _load_cifar10_train_dataset():
    dataset = Subset(
        datasets.CIFAR10(
            root=_CACHE_PATH / "data" / "cifar10",
            train=True,
            download=True,
            transform=None,
        ),
        range(_N_SAMPLES + _N_MEMBERS),
    )
    preprocessed_dataset = _TorchPreprocessedDataset(dataset, _IMAGE_TRANSFORM)
    return preprocessed_dataset


def _build_member_subset() -> Subset:
    cifar10_dataset = _load_cifar10_train_dataset()
    member_indices = list(range(_N_MEMBERS))
    return Subset(cifar10_dataset, member_indices)


def _build_audit_subset() -> Subset:
    cifar10_dataset = _load_cifar10_train_dataset()
    audit_indices = list(range(_N_SAMPLES))
    return Subset(cifar10_dataset, audit_indices)


def _build_calibration_subset() -> Subset:
    cifar10_dataset = _load_cifar10_train_dataset()
    calibration_indices = list(range(_N_SAMPLES, _N_SAMPLES + _N_MEMBERS))
    return Subset(cifar10_dataset, calibration_indices)


def _build_training_dataloader() -> DataLoader:
    member_subset = _build_member_subset()
    return DataLoader(
        member_subset, batch_size=_TRAIN_BATCH_SIZE, shuffle=False, drop_last=False
    )


def _build_torch_audit_dataset() -> MIADataset:
    audit_subset = _build_audit_subset()
    N = len(audit_subset)
    return make_mia_dataset_torch(
        train_dataset=Subset(audit_subset, range(N // 2)),
        test_dataset=Subset(audit_subset, range(N // 2, N)),
    )


def _build_torch_calibration_dataset() -> MIADataset:
    calibration_subset = _build_calibration_subset()
    N = len(calibration_subset)
    return make_mia_dataset_torch(
        train_dataset=Subset(calibration_subset, range(N // 2)),
        test_dataset=Subset(calibration_subset, range(N // 2, N)),
    )


def _train_resnet18_model(dataloader: DataLoader) -> nn.Module:
    base_model = resnet18(weights=ResNet18_Weights.DEFAULT)
    input_features = int(base_model.fc.in_features)

    classifier = []

    classifier.append(torch.nn.Linear(input_features, _CLASSIFIER_HIDDEN_UNITS))
    classifier.append(torch.nn.ReLU())

    for _ in range(_CLASSIFIER_HIDDEN_LAYERS - 1):
        classifier.append(
            torch.nn.Linear(_CLASSIFIER_HIDDEN_UNITS, _CLASSIFIER_HIDDEN_UNITS)
        )
        classifier.append(torch.nn.ReLU())

    classifier.append(torch.nn.Linear(_CLASSIFIER_HIDDEN_UNITS, 100))

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(base_model.parameters(), lr=0.0001)

    base_model.train()
    N = len(dataloader)
    for epoch in tqdm(range(_N_EPOCHS), desc="Epoch", leave=False):
        for step, (images, labels) in enumerate(
            tqdm(dataloader, desc="Data", total=N, leave=False)
        ):
            optimizer.zero_grad()
            outputs = base_model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            if step % 10 == 0:
                logger.info("Epoch %s, Step %s, Loss %s", epoch, step, loss.item())
    base_model.eval()

    logger.info("Resnet18 fine-tuning complete.")
    return base_model


def _build_shadow_pool(
    dataset: MIADataset, root_dir_shadow: Path
) -> LocalModelShadowModelPool:
    root_dir_shadow.mkdir(parents=True, exist_ok=True)
    model_paths, membership_masks = _train_shadow_models(
        dataset,
        root_dir_shadow,
        _N_SHADOW_MODELS,
        "resnet18-shadow",
    )
    wrapper_class = lambda model: TorchClassifierWrapper(
        model, criterion=nn.CrossEntropyLoss(reduction="none")
    )
    return LocalModelShadowModelPool(
        resampling_details=ResamplingDetails(membership_masks=membership_masks),
        model_paths=model_paths,
        # weights_only=False should be safe since we only load models we just
        # saved ourselves (although it opens a potential race-condition
        model_loader=lambda path: torch.load(path, weights_only=False),
        model_wrapper=wrapper_class,
    )


def _train_shadow_models(
    dataset: MIADataset,
    root_dir_shadow: Path,
    n_shadow_models: int,
    model_name: str,
) -> tuple[list[Path], list[list[bool]]]:
    n_samples = len(dataset)
    indices_list = resampling_indices_strict_half(n_shadow_models, n_samples)
    membership_masks = [indices_to_mask(idx, n_samples) for idx in indices_list]

    model_paths: list[Path] = []
    for i, member_indices in enumerate(
        tqdm(indices_list, desc="Training Shadow Models")
    ):
        shadow_model_path = (
            root_dir_shadow / f"{model_name}_shadow_{i}_n={len(indices_list)}.pkl"
        )
        model_paths.append(shadow_model_path)
        if not (TEST_MODE and shadow_model_path.exists()):
            shadow_dataset = Subset(dataset.ds, member_indices)
            shadow_dataloader = DataLoader(
                shadow_dataset, batch_size=_TRAIN_BATCH_SIZE, shuffle=False, drop_last=False
            )
            shadow_model = _train_resnet18_model(shadow_dataloader)
            torch.save(shadow_model, shadow_model_path)
        else:
            logger.critical("Using previously trained shadow model. Make sure "
                            "it was trained using the same structure, dataset "
                            "and random seed that is currently being used")

    return model_paths, membership_masks


def _load_torch_model_wrapper() -> TorchClassifierWrapper:
    training_dataloader = _build_training_dataloader()
    model = _train_resnet18_model(training_dataloader)
    return TorchClassifierWrapper(
        model, criterion=nn.CrossEntropyLoss(reduction="none")
    )


RESNET18_CIFAR10_SHADOW = PanameUseCase(
    name=f"{_DATASET_NAME}_{_MODEL_NAME}_torch",
    model_wrapper_factory=_load_torch_model_wrapper,
    audit_dataset_factory=_build_torch_audit_dataset,
    calibration_dataset_factory=_build_torch_calibration_dataset,
    dataloader_builder=make_dataloader_torch(batch_size=_AUDIT_BATCH_SIZE),
    shadow_model_pool_factory=_build_shadow_pool,
    target_model_name=_MODEL_NAME,
)
