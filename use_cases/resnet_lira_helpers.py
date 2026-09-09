# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Shared helpers for the WS2 LiRA / RMIA reproduction on CIFAR10/100.

This module centralizes the ResNet-18 re-head recipe, the CIFAR preprocessing
transforms and the shadow-pool layout so that ``scripts/train_shadow_pool.py``
and the two registered use cases (``cifar10_resnet_lira`` / ``cifar100_resnet_lira``)
agree on every shared constant:

- where the checkpoints and ``resampling_details.json`` live (``_CACHE_PATH``),
- how many shadow models / which resampling seed is pinned,
- how a ResNet-18 checkpoint is rebuilt and loaded.

WS2 note: the exact SGD / augmentation schedule is meant to be pinned at the
pre-flight gate (see the ticket). Only the ResNet-18 structure and the
train/eval preprocessing live here; the concrete hyper-parameters are exposed
on ``scripts/train_shadow_pool.py``.
"""

import json
import logging
from pathlib import Path

import torch
import torch.nn as nn
from torchvision import transforms
from torchvision.models import resnet18

from paname.config import _CACHE_PATH
from paname.extraction_techniques.mia.shadow_models.base import ResamplingDetails


logger = logging.getLogger(name="paname")

# Per-dataset constants shared by the training script and the use cases.
CIFAR_CONFIGS = {
    "cifar10": {
        "module_name": "torchvision.datasets.CIFAR10",
        "num_classes": 10,
        "n_train": 50_000,
        "n_test": 10_000,
        "mean": (0.4914, 0.4822, 0.4465),
        "std": (0.2470, 0.2435, 0.2616),
    },
    "cifar100": {
        "module_name": "torchvision.datasets.CIFAR100",
        "num_classes": 100,
        "n_train": 50_000,
        "n_test": 10_000,
        "mean": (0.5071, 0.4865, 0.4409),
        "std": (0.2673, 0.2564, 0.2762),
    },
}

# WS2 pinned shadow-pool construction (must match across build and scoring).
DEFAULT_SHADOW_COUNT = 10  # must be even for strict-half resampling
DEFAULT_RESAMPLING_SEED = 0
N_AUDIT_MEMBERS = 5_000
N_AUDIT_NON_MEMBERS = 5_000
AUDIT_BATCH_SIZE = 64


def num_classes(dataset: str) -> int:
    """Number of output classes for a given dataset name."""
    return CIFAR_CONFIGS[dataset]["num_classes"]


def shadow_dir(dataset: str) -> Path:
    """Directory holding the target/shadow checkpoints + resampling details."""
    return _CACHE_PATH / f"shadows_{dataset}"


def target_checkpoint_path(dataset: str) -> Path:
    """Path of the target model checkpoint."""
    return shadow_dir(dataset) / "target.pth"


def shadow_checkpoint_path(dataset: str, index: int) -> Path:
    """Path of a shadow model checkpoint (``index`` in ``[0, n_shadow)``)."""
    return shadow_dir(dataset) / f"shadow_{index}.pth"


def resampling_details_path(dataset: str) -> Path:
    """Path of the persisted resampling details JSON."""
    return shadow_dir(dataset) / "resampling_details.json"


def build_resnet18(num_classes: int) -> nn.Module:
    """Build a freshly initialised ResNet-18 re-headed for ``num_classes``.

    Parameters
    ----------
    num_classes : int
        Number of output classes (10 for CIFAR10, 100 for CIFAR100).

    Returns
    -------
    nn.Module
        An untrained ResNet-18 whose final ``fc`` is ``Linear(512, num_classes)``.
    """
    model = resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def load_resnet18_checkpoint(path: Path, num_classes: int) -> nn.Module:
    """Load a ResNet-18 checkpoint produced by ``train_shadow_pool.py``.

    Parameters
    ----------
    path : Path
        Checkpoint written with ``torch.save(model.state_dict(), path)``.
    num_classes : int
        Number of output classes the model was trained with.

    Returns
    -------
    nn.Module
        The loaded model in eval mode.
    """
    model = build_resnet18(num_classes)
    state_dict = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()
    return model


def make_train_transform(mean: tuple[float, float, float], std: tuple[float, float, float]):
    """Training preprocessing: random crop + flip + normalize (32x32 CIFAR)."""
    return transforms.Compose(
        [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )


def make_eval_transform(mean: tuple[float, float, float], std: tuple[float, float, float]):
    """Scoring preprocessing: identical normalization, no augmentation."""
    return transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )


def save_resampling_details(dataset: str, seed: int, n_shadow: int, out_dir: Path | None = None) -> None:
    """Persist the membership masks (plain JSON) for later pool construction.

    The masks are fully determined by ``(seed, n_shadow, n_pop)`` through
    :func:`paname.utils.resampling.resampling_indices_strict_half`, so every
    parallel training process writes the exact same payload (idempotent
    concurrent writes are safe).

    Parameters
    ----------
    dataset : str
        Dataset name (``cifar10`` or ``cifar100``).
    seed : int
        Resampling seed (must match the one used to train the shadows).
    n_shadow : int
        Number of shadow models (even).
    out_dir : Path or None
        Directory where the JSON is written. Defaults to :func:`shadow_dir`.
    """
    from paname.utils.resampling import indices_to_mask, resampling_indices_strict_half

    n_pop = CIFAR_CONFIGS[dataset]["n_train"]
    indices_list = resampling_indices_strict_half(n_shadow, n_pop, seed=seed)
    membership_masks = [indices_to_mask(indices, n_pop) for indices in indices_list]

    out_dir = out_dir or shadow_dir(dataset)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "seed": seed,
        "n_shadow": n_shadow,
        "n_pop": n_pop,
        "resampling_shadow": "HALF",
        "membership_masks": membership_masks,
    }
    path = out_dir / "resampling_details.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f)
    logger.info("Persisted resampling details to %s", path)


def load_resampling_details(dataset: str, from_dir: Path | None = None) -> ResamplingDetails:
    """Load the persisted resampling details into a ``ResamplingDetails``."""
    path = (from_dir or shadow_dir(dataset)) / "resampling_details.json"
    with open(path, encoding="utf-8") as f:
        payload = json.load(f)
    return ResamplingDetails(
        membership_masks=payload["membership_masks"],
        resampling_shadow=payload.get("resampling_shadow", "HALF"),
    )


def load_cifar(dataset: str, train: bool):
    """Load the raw torchvision CIFAR dataset (``transform=None``).

    Preprocessing is applied lazily by the scoring dataloader, so both the
    training script and the use cases share the exact same raw samples &
    ordering.
    """
    import torchvision.datasets as tv_datasets

    module_name = CIFAR_CONFIGS[dataset]["module_name"]
    cls = getattr(tv_datasets, module_name.rsplit(".", 1)[-1])
    return cls(root=_CACHE_PATH / "data" / dataset, train=train, download=True, transform=None)


def build_resnet_lira_use_case(dataset: str):
    """Build the WS2 LiRA/RMIA ``PanameUseCase`` for a CIFAR dataset.

    The use case wires a re-headed ResNet-18 target (loaded from the shadow
    directory), a 5k/5k audit split, the full 50k population in the exact
    shadow-training ordering (for calibration), and a local shadow pool built
    from the checkpoints + ``resampling_details.json`` persisted by
    ``scripts/train_shadow_pool.py``.

    Parameters
    ----------
    dataset : str
        Dataset name (``cifar10`` or ``cifar100``).

    Returns
    -------
    PanameUseCase
        Ready for registration in the CLI.
    """
    import functools

    import torch.nn as nn
    from torch.utils.data import Subset

    from paname.extraction_techniques.mia.shadow_models.local_model import LocalModelShadowModelPool
    from paname.io.dataset import MIADataset
    from paname.io.torch import make_dataloader_torch, make_mia_dataset_torch
    from paname.signal_extraction.model_wrappers.torch_classifier import TorchClassifierWrapper
    from paname.use_case import PanameUseCase

    cfg = CIFAR_CONFIGS[dataset]
    n_classes = cfg["num_classes"]
    eval_transform = make_eval_transform(cfg["mean"], cfg["std"])
    out_dir = shadow_dir(dataset)

    @functools.lru_cache(maxsize=1)
    def _train_ds():
        return load_cifar(dataset, train=True)

    @functools.lru_cache(maxsize=1)
    def _test_ds():
        return load_cifar(dataset, train=False)

    def _load_audit_dataset():
        return make_mia_dataset_torch(
            train_dataset=Subset(_train_ds(), range(N_AUDIT_MEMBERS)),  # members
            test_dataset=Subset(_test_ds(), range(N_AUDIT_NON_MEMBERS)),  # non-members
        )

    def _load_population_dataset():
        # Full 50k training split, natural index order == shadow-training population ordering.
        return make_mia_dataset_torch(train_dataset=_train_ds())

    def _load_model_wrapper():
        model = load_resnet18_checkpoint(target_checkpoint_path(dataset), n_classes)
        return TorchClassifierWrapper(model, criterion=nn.CrossEntropyLoss(reduction="none"))

    def _build_shadow_pool(_dataset: MIADataset, _root_dir: Path):
        return LocalModelShadowModelPool(
            resampling_details=load_resampling_details(dataset, from_dir=out_dir),
            model_paths=[shadow_checkpoint_path(dataset, i) for i in range(DEFAULT_SHADOW_COUNT)],
            model_loader=lambda p: load_resnet18_checkpoint(p, n_classes),
            model_wrapper=lambda m: TorchClassifierWrapper(m, criterion=nn.CrossEntropyLoss(reduction="none")),
        )

    return PanameUseCase(
        name=f"{dataset}_resnet18",
        model_wrapper_factory=_load_model_wrapper,
        audit_dataset_factory=_load_audit_dataset,
        calibration_dataset_factory=_load_population_dataset,
        dataloader_builder=make_dataloader_torch(batch_size=AUDIT_BATCH_SIZE, transform=eval_transform),
        target_model_name=f"resnet18_{dataset}",
        shadow_model_pool_factory=_build_shadow_pool,
    )
