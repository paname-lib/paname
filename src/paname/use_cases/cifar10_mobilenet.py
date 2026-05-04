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
from datasets import Dataset as ArrowDataset
from torch.utils.data import DataLoader
from torch.utils.data import Dataset as TorchDataset
from torch.utils.data import Subset
from torchvision import datasets, transforms
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

from paname.config import _CACHE_PATH, _HF_CACHE_DIR, _ONNX_CACHE_DIR
from paname.io.dataset import MIADataset
from paname.signal_extraction.model_wrappers.onnx_classifier import ONNXWrapper
from paname.signal_extraction.model_wrappers.torch_classifier import TorchBatch, TorchClassifierWrapper
from paname.use_cases.base import PanameUseCase


logger = logging.getLogger(name="paname")

_DATASET_NAME = "cifar10"
_MODEL_NAME = "mobilenet_v3_small"
_N_EPOCHS = 1
_N_SAMPLES = 100
_N_MEMBERS = _N_SAMPLES // 2
_N_NON_MEMBERS = _N_SAMPLES - _N_MEMBERS
_TRAIN_BATCH_SIZE = 32
_AUDIT_BATCH_SIZE = 32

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
    return datasets.CIFAR10(root=_CACHE_PATH / "data", train=True, download=True, transform=None)


def _build_member_subset() -> Subset:
    cifar10_dataset = _load_cifar10_train_dataset()
    member_indices = list(range(_N_MEMBERS))
    return Subset(cifar10_dataset, member_indices)


def _build_audit_subset() -> Subset:
    cifar10_dataset = _load_cifar10_train_dataset()
    audit_indices = list(range(_N_SAMPLES))
    return Subset(cifar10_dataset, audit_indices)


def _train_mobilenet_model(dataloader: DataLoader) -> nn.Module:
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
    return DataLoader(preprocessed_dataset, batch_size=_TRAIN_BATCH_SIZE, shuffle=False, drop_last=False)


def _build_audit_dataset() -> MIADataset:
    _HF_CACHE_DIR.mkdir(exist_ok=True, parents=True)
    audit_subset = _build_audit_subset()

    def audit_dataset_generator():
        for idx, (x, y) in enumerate(audit_subset):  # type: ignore[misc]
            membership = 1 if idx < _N_MEMBERS else 0
            yield {"x": x, "y": y, "membership": membership}

    arrow_dataset = ArrowDataset.from_generator(
        audit_dataset_generator, cache_dir=_HF_CACHE_DIR  # type: ignore[arg-type]
    )
    return MIADataset(arrow_dataset)


def _transform_hf_batch_to_torch(sample):
    return {"x": [_IMAGE_TRANSFORM(x) for x in sample["x"]], "y": sample["y"]}


def _torch_dataloader_builder(dataset: MIADataset, batch_size: int = _AUDIT_BATCH_SIZE) -> DataLoader:
    def data_collate(batch) -> TorchBatch:
        return (
            torch.cat([sample["x"].unsqueeze(0) for sample in batch]),
            torch.LongTensor([sample["y"] for sample in batch]),
        )

    arrow_dataset = dataset.huggingface_dataset.with_transform(_transform_hf_batch_to_torch)
    return DataLoader(
        arrow_dataset,  # type: ignore[arg-type]
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        collate_fn=data_collate,
    )


def _onnx_dataloader_builder(dataset: MIADataset, batch_size: int = _AUDIT_BATCH_SIZE) -> DataLoader:
    def data_collate(batch):
        return {
            "input": np.stack([sample["input"] for sample in batch]),
            "output": np.array([sample["output"] for sample in batch]),
        }

    def transform_for_onnx(sample):
        transformed = [_IMAGE_TRANSFORM(x).numpy() for x in sample["x"]]
        return {"input": transformed, "output": sample["y"]}

    arrow_dataset = dataset.huggingface_dataset.with_transform(transform_for_onnx)
    return DataLoader(
        arrow_dataset,  # type: ignore[arg-type]
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        collate_fn=data_collate,
    )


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
        opset_version=12,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},
    )
    return model_path


def _load_onnx_model_wrapper() -> ONNXWrapper:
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
    audit_dataset_factory=_build_audit_dataset,
    dataloader_builder=_torch_dataloader_builder,
    target_model_name=_MODEL_NAME,
)


ONNX_IMAGE_CLASSIFIER_CIFAR10 = PanameUseCase(
    name=f"{_DATASET_NAME}_{_MODEL_NAME}_onnx",
    model_wrapper_factory=_load_onnx_model_wrapper,
    audit_dataset_factory=_build_audit_dataset,
    dataloader_builder=_onnx_dataloader_builder,
    target_model_name=_MODEL_NAME,
)
