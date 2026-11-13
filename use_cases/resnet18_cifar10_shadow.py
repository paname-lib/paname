# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""
To run :
uv run python scripts/run_mia.py run-mia --use-case-name RESNET18_CIFAR10_SHADOW --mias Loss LiRA RMIA

This is an RMIA / LiRA-offline setup.

The target model and the audited (member / non-member) samples come from the
CIFAR-10 TRAIN set, while the shadow model pool is trained on the CIFAR-10
TEST set, which is disjoint from the audited points. The configured pipeline
builds the shadow pool from the *calibration* dataset (`run_mia.py`),
so none of the shadow ("reference") models ever trains on an audited sample.
They thus provide the reference/out signals on independent data that RMIA
(Zarifzadeh & Rahimian et al., 2024, arXiv:2405.12130) and LiRA in its offline
mode (Carlini et al., "Membership Inference Attacks From First Principles",
2022, arXiv:2112.03570) are built on.

  - target model                      <- fine-tuned on small CIFAR-10 TRAIN member set
  - audit set (members + non-members) <- CIFAR-10 TRAIN
  - shadow model pool                 <- trained on CIFAR-10 TEST (reference distribution,
                                         disjoint from audited points => RMIA / LiRA-offline)
  - calibration data                  <- CIFAR-10 TEST (same data the shadow pool is trained on)
  - Loss / LiRA / RMIA                <- baseline-vs-likelihood-ratio comparison
"""

# TODO: better data split handling between the different phases (train, shadow train and audit)
# TODO: change underlying model to Wide_ResNet50_2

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

# --- LiRA/RMIA paper-mirroring settings ------------------------------------
# _SMALL_SCALE keeps the default run fast/CI-friendly. Set it to False for a
# paper-scale reproduction: a larger member (target training) set, more shadow
# models and a longer fine-tune, mirroring the LiRA paper's CIFAR-10 experiment
# where the target model is trained on a small slice of the training data.
_SMALL_SCALE = True

if _SMALL_SCALE:
    _N_EPOCHS = 5
    _N_MEMBERS = 100  # target-model fine-tune set (from CIFAR-10 train)
    _N_NON_MEMBERS = 100  # audit non-members (from CIFAR-10 train)
    _N_CALIBRATION = 100  # calibration set AND shadow-model training set (from CIFAR-10 test)
    _N_SHADOW_MODELS = 32  # paper uses hundreds; small here for smoke tests
    _CLASSIFIER_HIDDEN_UNITS = 64
else:
    # Paper scale: target model fine-tuned on ~5,000 CIFAR-10 images.
    _N_EPOCHS = 20
    _N_MEMBERS = 5000
    _N_NON_MEMBERS = 5000
    _N_CALIBRATION = 5000
    _N_SHADOW_MODELS = 128
    _CLASSIFIER_HIDDEN_UNITS = 512

_TRAIN_BATCH_SIZE = 32
_AUDIT_BATCH_SIZE = 32
_CLASSIFIER_HIDDEN_LAYERS = 2


def _build_torch_audit_dataset():
    return build_torch_audit_dataset(_N_MEMBERS, _N_NON_MEMBERS)


def _build_torch_calibration_dataset():
    # Calibration data drawn from the held-out CIFAR-10 TEST set. run_mia.py
    # feeds this same dataset to shadow_model_pool_factory, so it is both the
    # calibration data AND the disjoint reference distribution the shadow
    # (reference) models are trained on (RMIA / LiRA-offline).
    return build_torch_calibration_dataset(_N_CALIBRATION)


def _make_resnet18_classifier_head(in_features: int) -> nn.Sequential:
    # Only the classification head is fine-tuned. To reproduce the paper's
    # overfitting regime more faithfully at paper scale, fine-tuning the whole
    # backbone (instead of the head alone) is the main lever.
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
    # The shadow pool is built on the CALIBRATION (CIFAR-10 TEST) dataset, which
    # run_mia.py passes in here and which is disjoint from the audited TRAIN
    # samples. Each shadow model is trained on a strict half of that reference
    # data, so the pool forms an RMIA / LiRA-offline *reference distribution*
    # rather than a transductive in/out pool over the audited points.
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
    # Each shadow ("reference") model is trained on a random strict half of the
    # calibration (CIFAR-10 TEST) data. Because that data is disjoint from the
    # audited TRAIN samples, these are all "out" / reference models with respect
    # to the audited points — the RMIA / LiRA-offline reference distribution.
    indices_list = resampling_indices_strict_half(n_shadow_models, n_samples)
    membership_masks = [indices_to_mask(idx, n_samples) for idx in indices_list]

    model_paths: list[Path] = []
    for i, member_indices in enumerate(tqdm(indices_list, desc="Training Shadow Models")):
        shadow_model_path = root_dir_shadow / f"{model_name}_shadow_{i}_n={len(indices_list)}.pkl"
        model_paths.append(shadow_model_path)
        if not (_SMALL_SCALE and shadow_model_path.exists()):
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
