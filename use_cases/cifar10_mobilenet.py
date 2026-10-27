# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""
To run :
uv run python scripts/run_mia.py run-mia --use-case-name TORCH_IMAGE_CLASSIFIER_CIFAR10 --mias Loss
uv run python scripts/run_mia.py run-mia --use-case-name ONNX_IMAGE_CLASSIFIER_CIFAR10 --mias Loss
"""

import functools
import logging

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset as TorchDataset
from torch.utils.data import Subset
from torchvision import datasets, transforms
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

from paname.config import _CACHE_PATH, _ONNX_CACHE_DIR
from paname.io.dataset import DataLoader, MIADataset
from paname.io.torch import make_dataloader_torch, make_mia_dataset_torch
from paname.signal_extraction.model_wrappers.torch_classifier import TorchClassifierWrapper
from paname.use_case import PanameUseCase


try:
    from paname.signal_extraction.model_wrappers.onnx_classifier import ONNXWrapper
except ImportError:
    ONNXWrapper = None


logger = logging.getLogger(f"paname.{__name__}")

_DATASET_NAME = "cifar10"
_MODEL_NAME = "mobilenet_v3_small"
_N_EPOCHS = 1
_N_SAMPLES = 100
_N_MEMBERS = _N_SAMPLES // 2
_N_NON_MEMBERS = _N_SAMPLES - _N_MEMBERS
_TRAIN_BATCH_SIZE = 32
_AUDIT_BATCH_SIZE = 32
_SEED = 42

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
    return datasets.CIFAR10(root=_CACHE_PATH / "data" / "cifar10", train=True, download=True, transform=None)


def _build_member_subset() -> Subset:
    cifar10_dataset = _load_cifar10_train_dataset()
    member_indices = list(range(_N_MEMBERS))
    return Subset(cifar10_dataset, member_indices)


def _build_audit_subset() -> Subset:
    cifar10_dataset = _load_cifar10_train_dataset()
    audit_indices = list(range(_N_SAMPLES))
    return Subset(cifar10_dataset, audit_indices)


def _train_mobilenet_model(dataloader: DataLoader) -> nn.Module:
    with torch.random.fork_rng():
        torch.manual_seed(_SEED)
        base_model = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT)
        input_features = int(base_model.classifier[0].in_features)  # type: ignore[index]
        base_model.classifier = nn.Sequential(
            nn.Linear(input_features, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 10),
        )

        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(base_model.parameters(), lr=0.0001)

        base_model.train()
        for epoch in range(_N_EPOCHS):
            for step, (images, labels) in enumerate(dataloader):
                optimizer.zero_grad()
                outputs = base_model(images)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                if step % 10 == 0:
                    logger.info("Epoch %s, Step %s, Loss %s", epoch, step, loss.item())

        logger.info("MobileNet fine-tuning complete.")
        return base_model


def _build_training_dataloader() -> DataLoader:
    member_subset = _build_member_subset()
    preprocessed_dataset = _TorchPreprocessedDataset(member_subset, _IMAGE_TRANSFORM)
    return DataLoader(
        preprocessed_dataset,
        batch_size=_TRAIN_BATCH_SIZE,
        shuffle=False,
        drop_last=False,
        generator=torch.Generator().manual_seed(_SEED),
    )


def _build_torch_audit_dataset() -> MIADataset:
    audit_subset = _build_audit_subset()
    return make_mia_dataset_torch(
        train_dataset=Subset(audit_subset, range(_N_MEMBERS)),
        test_dataset=Subset(audit_subset, range(_N_MEMBERS, _N_SAMPLES)),
    )


def _transform_for_onnx(x):
    return _IMAGE_TRANSFORM(x).numpy()


def _onnx_collate(batch):
    return {
        "input": np.stack([x for x, _ in batch]),
        "output": np.asarray([y for _, y in batch]),
    }


def _load_torch_model_wrapper() -> TorchClassifierWrapper:
    training_dataloader = _build_training_dataloader()
    model = _train_mobilenet_model(training_dataloader)
    return TorchClassifierWrapper(model, criterion=nn.CrossEntropyLoss(reduction="none"))


def _export_onnx_model(model: nn.Module, batch_inputs: torch.Tensor):
    _ONNX_CACHE_DIR.mkdir(exist_ok=True, parents=True)
    model_path = _ONNX_CACHE_DIR / "mobilenet_v3_small_cifar10.onnx"
    torch.onnx.export(
        model,
        batch_inputs,  # type: ignore
        model_path,
        export_params=True,
        # NOTE: fix the version depends on the installed backend
        # opset_version=12,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},
    )
    return model_path


def _load_onnx_model_wrapper():
    if ONNXWrapper is None:
        raise ImportError(
            "`onnx` or `onnxruntime` is not available, install project with right extras including "
            "`--extra onnx-cpu` or `--extra onnx-gpu`"
        )
    training_dataloader = _build_training_dataloader()
    first_batch = next(iter(training_dataloader))
    model = _train_mobilenet_model(training_dataloader)
    model_path = _export_onnx_model(model, first_batch[0])
    return ONNXWrapper(
        model_path,
        target_key="output",
        criterion=torch.nn.CrossEntropyLoss(reduction="none"),
        output_process_fn=lambda y, y_hat: (torch.from_numpy(y), torch.from_numpy(y_hat)),
    )


TORCH_IMAGE_CLASSIFIER_CIFAR10 = PanameUseCase(
    name=f"{_DATASET_NAME}_{_MODEL_NAME}_torch",
    model_wrapper_factory=_load_torch_model_wrapper,
    audit_dataset_factory=_build_torch_audit_dataset,
    dataloader_builder=make_dataloader_torch(batch_size=_AUDIT_BATCH_SIZE, transform=_IMAGE_TRANSFORM, seed=_SEED),
    target_model_name=_MODEL_NAME,
    seed=_SEED,
)


ONNX_IMAGE_CLASSIFIER_CIFAR10 = (
    PanameUseCase(
        name=f"{_DATASET_NAME}_{_MODEL_NAME}_onnx",
        model_wrapper_factory=_load_onnx_model_wrapper,
        audit_dataset_factory=_build_torch_audit_dataset,
        dataloader_builder=make_dataloader_torch(
            batch_size=_AUDIT_BATCH_SIZE,
            collate_fn=_onnx_collate,
            transform=_transform_for_onnx,
            seed=_SEED,
        ),
        target_model_name=_MODEL_NAME,
        seed=_SEED,
    )
    if ONNXWrapper is not None
    else None
)
