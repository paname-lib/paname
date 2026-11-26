# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""
To run :
uv run paname mia run --use-case-name TORCH_IMAGE_CLASSIFIER_CIFAR10 --mias Loss
uv run paname mia run --use-case-name ONNX_IMAGE_CLASSIFIER_CIFAR10 --mias Loss
"""

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

from paname.config import _ONNX_CACHE_DIR
from paname.io.torch import make_dataloader_builder_torch
from paname.signal_extraction.model_wrappers.torch_classifier import TorchClassifierWrapper
from paname.use_case import PanameUseCase
from paname_use_cases.utils.cifar10_helpers import (
    CIFAR10_NUM_CLASSES,
    CIFAR10_TRANSFORM,
    build_torch_audit_dataset,
    build_training_dataloader,
    make_classifier_wrapper,
    train_model,
)


try:
    from paname.signal_extraction.model_wrappers.onnx import ONNXWrapper
except ImportError:
    ONNXWrapper = None


_DATASET_NAME = "cifar10"
_MODEL_NAME = "mobilenet_v3_small"
_N_EPOCHS = 1
_N_MEMBERS = 100
_N_NON_MEMBERS = 100
_TRAIN_BATCH_SIZE = 32
_AUDIT_BATCH_SIZE = 32
_SEED = 42


def _build_torch_audit_dataset():
    return build_torch_audit_dataset(_N_MEMBERS, _N_NON_MEMBERS)


def _make_mobilenet_classifier_head(in_features: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_features, 128),
        nn.ReLU(),
        nn.Dropout(0.2),
        nn.Linear(128, CIFAR10_NUM_CLASSES),
    )


def _train_mobilenet_model(dataloader: DataLoader) -> nn.Module:
    with torch.random.fork_rng():
        torch.manual_seed(_SEED)
        base_model = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT)
        input_features = int(base_model.classifier[0].in_features)  # type: ignore[index]
        base_model.classifier = _make_mobilenet_classifier_head(input_features)
        return train_model(base_model, dataloader, _N_EPOCHS, model_name="MobileNet")


def _load_torch_model_wrapper() -> TorchClassifierWrapper:
    training_dataloader = build_training_dataloader(_N_MEMBERS, _TRAIN_BATCH_SIZE, seed=_SEED)
    model = _train_mobilenet_model(training_dataloader)
    return make_classifier_wrapper(model)


def _transform_for_onnx(x):
    return CIFAR10_TRANSFORM(x).numpy()


def _onnx_collate(batch):
    return {
        "input": np.stack([x for x, _ in batch]),
        "output": np.asarray([y for _, y in batch]),
    }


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
    training_dataloader = build_training_dataloader(_N_MEMBERS, _TRAIN_BATCH_SIZE, seed=_SEED)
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
    dataloader_builder=make_dataloader_builder_torch(
        batch_size=_AUDIT_BATCH_SIZE, transform=CIFAR10_TRANSFORM, seed=_SEED
    ),
    target_model_name=_MODEL_NAME,
    seed=_SEED,
)


ONNX_IMAGE_CLASSIFIER_CIFAR10 = (
    PanameUseCase(
        name=f"{_DATASET_NAME}_{_MODEL_NAME}_onnx",
        model_wrapper_factory=_load_onnx_model_wrapper,
        audit_dataset_factory=_build_torch_audit_dataset,
        dataloader_builder=make_dataloader_builder_torch(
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
