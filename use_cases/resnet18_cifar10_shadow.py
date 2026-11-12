# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""
To run :
uv run python scripts/run_mia.py run-mia --use-case-name RESNET18_CIFAR10_SHADOW --mias Loss LiRA RMIA
"""

# TODO: better data split handling between the different phases (train, shadow train and audit)
# TODO: change underlying model to Wide_ResNet50_2
# TODO: increase data... use cifar test set as well? maybe at least to test accuracy of main model and shadow models.

import logging
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision.models import ResNet18_Weights, resnet18
from tqdm import tqdm

from paname.extraction_techniques.mia.shadow_models.pools.base import ResamplingDetails
from paname.extraction_techniques.mia.shadow_models.pools.local_model import LocalModelShadowModelPool
from paname.io.dataset import MIADataset
from paname.io.torch import make_dataloader_torch
from paname.signal_extraction.model_wrappers.torch_classifier import TorchClassifierWrapper
from paname.use_case import PanameUseCase
from paname.utils.resampling import indices_to_mask, resampling_indices_strict_half
from use_cases.utils.cifar10_helpers import (
    CIFAR10_NUM_CLASSES,
    CIFAR10_TRANSFORM,
    TorchPreprocessedDataset,
    build_torch_audit_dataset,
    build_torch_calibration_dataset,
    build_training_dataloader,
    make_classifier_wrapper,
    train_model,
)


logger = logging.getLogger(name="paname")
torch.manual_seed(4)
np.random.seed(4)

_DATASET_NAME = "cifar10"
_MODEL_NAME = "resnet18"
TEST_MODE = True
_N_EPOCHS = 5
_N_MEMBERS = 100
_N_NON_MEMBERS = 100
_N_SHADOW_MODELS = 32

_TRAIN_BATCH_SIZE = 32
_AUDIT_BATCH_SIZE = 32
_CLASSIFIER_HIDDEN_UNITS = 64 if TEST_MODE else 512
_CLASSIFIER_HIDDEN_LAYERS = 2


def _build_torch_audit_dataset():
    return build_torch_audit_dataset(_N_MEMBERS, _N_NON_MEMBERS)


def _build_torch_calibration_dataset():
    return build_torch_calibration_dataset(_N_MEMBERS)


def _make_resnet18_classifier_head(in_features: int) -> nn.Sequential:
    classifier = [
        torch.nn.Linear(in_features, _CLASSIFIER_HIDDEN_UNITS),
        torch.nn.ReLU(),
    ]
    for _ in range(_CLASSIFIER_HIDDEN_LAYERS - 1):
        classifier.append(torch.nn.Linear(_CLASSIFIER_HIDDEN_UNITS, _CLASSIFIER_HIDDEN_UNITS))
        classifier.append(torch.nn.ReLU())
    classifier.append(torch.nn.Linear(_CLASSIFIER_HIDDEN_UNITS, CIFAR10_NUM_CLASSES))
    return torch.nn.Sequential(*classifier)


def _train_resnet18_model(dataloader: DataLoader) -> nn.Module:
    base_model = resnet18(weights=ResNet18_Weights.DEFAULT)
    base_model.fc = _make_resnet18_classifier_head(  # type: ignore[assignment]
        int(base_model.fc.in_features)
    )
    return train_model(base_model, dataloader, _N_EPOCHS, model_name="Resnet18", use_tqdm=True)


def _build_shadow_pool(dataset: MIADataset, root_dir_shadow: Path) -> LocalModelShadowModelPool:
    root_dir_shadow.mkdir(parents=True, exist_ok=True)
    model_paths, membership_masks = _train_shadow_models(
        dataset,
        root_dir_shadow,
        _N_SHADOW_MODELS,
        "resnet18-shadow",
    )
    return LocalModelShadowModelPool(
        resampling_details=ResamplingDetails(membership_masks=membership_masks),
        model_paths=model_paths,
        # weights_only=False should be safe since we only load models we just
        # saved ourselves (although it opens a potential race-condition
        model_loader=lambda path: torch.load(path, weights_only=False),
        model_wrapper=make_classifier_wrapper,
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
    for i, member_indices in enumerate(tqdm(indices_list, desc="Training Shadow Models")):
        shadow_model_path = root_dir_shadow / f"{model_name}_shadow_{i}_n={len(indices_list)}.pkl"
        model_paths.append(shadow_model_path)
        if not (TEST_MODE and shadow_model_path.exists()):
            shadow_dataset = TorchPreprocessedDataset(
                Subset(dataset.ds, member_indices),  # type: ignore[arg-type]
                CIFAR10_TRANSFORM,
            )
            shadow_dataloader = DataLoader(shadow_dataset, batch_size=_TRAIN_BATCH_SIZE, shuffle=False, drop_last=False)
            shadow_model = _train_resnet18_model(shadow_dataloader)
            torch.save(shadow_model, shadow_model_path)
        else:
            logger.critical(
                "Using previously trained shadow model. Make sure "
                "it was trained using the same structure, dataset "
                "and random seed that is currently being used"
            )

    return model_paths, membership_masks


def _load_torch_model_wrapper() -> TorchClassifierWrapper:
    training_dataloader = build_training_dataloader(_N_MEMBERS, _TRAIN_BATCH_SIZE)
    model = _train_resnet18_model(training_dataloader)
    return make_classifier_wrapper(model)


RESNET18_CIFAR10_SHADOW = PanameUseCase(
    name=f"{_DATASET_NAME}_{_MODEL_NAME}_torch",
    model_wrapper_factory=_load_torch_model_wrapper,
    audit_dataset_factory=_build_torch_audit_dataset,
    calibration_dataset_factory=_build_torch_calibration_dataset,
    dataloader_builder=make_dataloader_torch(batch_size=_AUDIT_BATCH_SIZE, transform=CIFAR10_TRANSFORM),
    shadow_model_pool_factory=_build_shadow_pool,
    target_model_name=_MODEL_NAME,
)
