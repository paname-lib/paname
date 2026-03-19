# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

"""CIFAR-10 + MobileNetV3-Small zoo entries — image classification (PyTorch & ONNX)."""

from functools import partial
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from datasets import Dataset as ArrowDataset
from datasets import Features, Image, Value, concatenate_datasets
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import CIFAR10
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

from paname.config import DATASETS_CACHE_DIR, MODELS_CACHE_DIR
from paname.io.dataset import MIADataset
from paname.signal_extraction.estimators.onnx_classifier import ONNXWrapper
from paname.signal_extraction.estimators.torch_classifier import TorchClassifierWrapper
from paname.zoo.base import ZooEntry, ZooEntryCard
from paname.zoo.utils import build_torch_image_dataloader


SEED = 42
N_MEMBERS = 200
N_NON_MEMBERS = 200
N_EPOCHS = 1
BATCH_SIZE = 32
LR = 1e-3


DATA_ROOT = DATASETS_CACHE_DIR / "cifar10"
ONNX_PATH = MODELS_CACHE_DIR / "target" / "mobilenet_v3_small.onnx"


IMAGE_TRANSFORM = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ]
)


# --- Internal helpers ---


def _get_cifar10():
    """Download CIFAR-10 via torchvision (cached)."""
    train = CIFAR10(root=DATA_ROOT, train=True, download=True)
    test = CIFAR10(root=DATA_ROOT, train=False, download=True)
    return train, test


def _subset_indices(n_total: int, n_select: int, seed: int) -> list[int]:
    rng = np.random.default_rng(seed)
    return rng.permutation(n_total)[:n_select].tolist()


def _torchvision_to_arrow(tv_dataset, indices) -> ArrowDataset:
    """Convert a torchvision subset to an Arrow dataset with Image feature."""
    imgs = [tv_dataset[i][0] for i in indices]
    labels = [int(tv_dataset[i][1]) for i in indices]
    return ArrowDataset.from_dict(
        {"img": imgs, "label": labels},
        features=Features({"img": Image(), "label": Value("int64")}),
    )


def _build_model() -> nn.Module:
    """Create a fresh MobileNetV3-Small with a 10-class head."""
    model = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT)
    in_features = int(model.classifier[0].in_features)  # type: ignore
    model.classifier = nn.Sequential(nn.Linear(in_features, 128), nn.ReLU(), nn.Dropout(0.2), nn.Linear(128, 10))
    return model


def _train_model(tv_train, member_indices):
    """Fine-tune MobileNetV3-Small on the member subset (from torchvision indices)."""
    model = _build_model()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)

    def collate(items):
        x = torch.stack([IMAGE_TRANSFORM(tv_train[i][0]) for i in items])
        y = torch.tensor([tv_train[i][1] for i in items], dtype=torch.long)
        return x, y

    loader = DataLoader(member_indices, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate)

    model.train()
    for _ in range(N_EPOCHS):
        for images, labels in loader:
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()

    model.eval()
    return model


# --- Zoo entry callables ---


def _load_target_model():
    tv_train, _ = _get_cifar10()
    member_indices = _subset_indices(len(tv_train), N_MEMBERS, SEED)
    return _train_model(tv_train, member_indices)


def _load_model_wrapper(model):
    criterion = nn.CrossEntropyLoss(reduction="none")
    return TorchClassifierWrapper(model, criterion)


def _load_target_model_dataset() -> MIADataset:
    tv_train, tv_test = _get_cifar10()

    member_indices = _subset_indices(len(tv_train), N_MEMBERS, SEED)
    non_member_indices = _subset_indices(len(tv_test), N_NON_MEMBERS, SEED)

    members = _torchvision_to_arrow(tv_train, member_indices)
    members = members.map(lambda _: {"membership": 1})

    non_members = _torchvision_to_arrow(tv_test, non_member_indices)
    non_members = non_members.map(lambda _: {"membership": 0})

    return MIADataset(concatenate_datasets([members, non_members]))


# Closure: bake the transform into the dataloader builder
_dataloader_builder = partial(build_torch_image_dataloader, transform=IMAGE_TRANSFORM)


# --- Shadow model helpers ---


def _train_shadow(mia_dataset: MIADataset) -> nn.Module:
    """Train a shadow MobileNetV3-Small from an Arrow MIADataset."""
    model = _build_model()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)

    loader = _dataloader_builder(mia_dataset, batch_size=BATCH_SIZE, shuffle=True)

    model.train()
    for _ in range(N_EPOCHS):
        for images, labels in loader:
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()

    model.eval()
    return model


def _save_shadow(model: nn.Module, path: Path) -> None:
    torch.save(model.state_dict(), path)


def _load_shadow(path: Path) -> nn.Module:
    model = _build_model()
    model.load_state_dict(torch.load(path, weights_only=True))
    model.eval()
    return model


# --- ONNX-specific helpers ---


def _train_and_export_onnx(tv_train, member_indices) -> Path:
    """Fine-tune MobileNetV3-Small and export to ONNX."""
    if ONNX_PATH.exists():
        return ONNX_PATH

    model = _train_model(tv_train, member_indices)

    ONNX_PATH.parent.mkdir(parents=True, exist_ok=True)
    dummy_input = torch.randn(1, 3, 224, 224)
    torch.onnx.export(
        model,
        dummy_input,  # type: ignore
        ONNX_PATH,
        export_params=True,
        opset_version=12,  # NOTE: what impact ?
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={
            "input": {0: "batch_size"},
            "output": {0: "batch_size"},
        },
    )
    return ONNX_PATH


def _build_onnx_image_dataloader(
    dataset: MIADataset,
    transform=IMAGE_TRANSFORM,
    image_column: str = "img",
    label_column: str = "label",
    batch_size: int = 32,
    shuffle: bool = False,
    drop_last: bool = False,
) -> DataLoader:
    """DataLoader that produces ``{"input": np.ndarray, "output": np.ndarray}`` dicts."""

    def apply_transform(examples):
        examples["pixel_values"] = [transform(img) for img in examples[image_column]]
        return examples

    def collate(items):
        x = torch.stack([item["pixel_values"] for item in items]).numpy()
        y = np.array([item[label_column] for item in items], dtype=np.int64)
        return {"input": x, "output": y}

    ds = dataset.huggingface_dataset.with_transform(apply_transform)
    return DataLoader(
        ds,  # type: ignore
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        collate_fn=collate,
    )


def _load_target_model_onnx() -> Path:
    tv_train, _ = _get_cifar10()
    member_indices = _subset_indices(len(tv_train), N_MEMBERS, SEED)
    return _train_and_export_onnx(tv_train, member_indices)


def _load_model_wrapper_onnx(model_path: Path):
    return ONNXWrapper(
        model_path,
        target_key="output",
        criterion=torch.nn.CrossEntropyLoss(reduction="none"),
        output_process_fn=lambda y, y_hat: (torch.from_numpy(y), torch.from_numpy(y_hat)),
    )


# --- Entries ---

cifar10_mobilenet = ZooEntry(
    card=ZooEntryCard(
        name="cifar10-mobilenet-v3",
        modality="image",
        task="classification",
        framework="pytorch",
        description="CIFAR-10 + MobileNetV3-Small (fine-tuned 1 epoch on 200 samples).",
    ),
    load_target_model=_load_target_model,
    load_model_wrapper=_load_model_wrapper,
    load_target_model_dataset=_load_target_model_dataset,
    load_population_dataset=None,
    dataloader_builder=_dataloader_builder,
    train_shadow_fn=_train_shadow,
    save_shadow_fn=_save_shadow,
    load_shadow_fn=_load_shadow,
    shadow_model_ext=".pth",
)

cifar10_mobilenet_onnx = ZooEntry(
    card=ZooEntryCard(
        name="cifar10-mobilenet-v3-onnx",
        modality="image",
        task="classification",
        framework="onnx",
        description="CIFAR-10 + MobileNetV3-Small exported to ONNX (fine-tuned 1 epoch on 200 samples).",
    ),
    load_target_model=_load_target_model_onnx,
    load_model_wrapper=_load_model_wrapper_onnx,
    load_target_model_dataset=_load_target_model_dataset,
    load_population_dataset=None,
    dataloader_builder=_build_onnx_image_dataloader,
    train_shadow_fn=None,
)
