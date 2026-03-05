# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

# pylint: disable=redefined-outer-name

import json
import logging
import logging.config
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.data import Dataset as TorchDataset
from torch.utils.data import Subset
from torchvision import datasets, transforms
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

from paname.config import _ONNX_CACHE_DIR, env_config
from paname.signal_extractor.base import LossEstimator, LossGradientEstimator


logging.config.dictConfig(json.loads(env_config.logging_conf_str))
logger = logging.getLogger(name="scripts")

BatchLoss = Sequence[float]


def train_custom_wrapped_model(dataloader: torch.utils.data.DataLoader) -> nn.Module:
    N_EPOCHS = 1

    # Define model
    base_model = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT)
    input_features = int(base_model.classifier[0].in_features)  # type: ignore
    base_model.classifier = nn.Sequential(
        nn.Linear(input_features, 128), nn.ReLU(), nn.Dropout(0.2), nn.Linear(128, 10)
    )

    # Fine-tune the pre-trained model on CIFAR-10
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(base_model.parameters(), lr=0.0001)

    # Finetuning for N_EPOCHS
    base_model.train()
    for epoch in range(N_EPOCHS):
        for i, (images, labels) in enumerate(dataloader):
            optimizer.zero_grad()
            outputs = base_model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            logging.info("Epoch %s, Step %s, Loss %s", epoch, i, loss.item())
    logging.info("Model fine-tuning complete.")

    return base_model


if __name__ == "__main__":

    ########################### USER DEFINED : TRAINING SCENARIO (OPTIONAL) #############################

    # Instanciate Dataset with raw data
    cifar10_dataset = datasets.CIFAR10(root="./data", train=True, download=True, transform=None)
    train_indices = list(range(len(cifar10_dataset) // 100))
    original_dataset = Subset(cifar10_dataset, train_indices)

    # Pre-processing & augmentation from user
    user_transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ]
    )

    # Pre-processed Dataset

    class TorchPreprocessedDataset(TorchDataset):
        """
        Applies a transform to a dataset (or subset) on the fly.
        """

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

    preprocessed_dataset: TorchDataset = TorchPreprocessedDataset(original_dataset, user_transform)

    # dataloader
    dataloader = DataLoader(preprocessed_dataset, batch_size=8)
    batch = next(iter(dataloader))

    # Train model
    model = train_custom_wrapped_model(dataloader)

    # Export it
    model_path = _ONNX_CACHE_DIR / "mobilenet_v3_small.onnx"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        batch[0],  # type: ignore
        model_path,
        export_params=True,
        opset_version=12,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={
            "input": {0: "batch_size"},
            "output": {0: "batch_size"},
        },
    )

    logging.info("Exported model to %s...", model_path)

    ######################## USER DEFINED : PANAME ADAPTERS ###############################

    ## TODO Add script on membership inference

    ## Instanciate Target Model Wrapper (natively provided by Paname in this sample/common case)
    from paname.signal_extractor.onnx_signal_extractor import ONNXSignalExtractor

    custom_wrapped_model = ONNXSignalExtractor(
        model_path,
        target_key="output",
        criterion=torch.nn.CrossEntropyLoss(reduction="none"),
        output_process_fn=lambda y, y_hat: (torch.from_numpy(y), torch.from_numpy(y_hat)),
        model_task="torch_classifier_model",
    )

    ########################### MODEL ACCESS  #############################

    # Loss computation only runs on LossEstimator
    def compute_loss(loss_estimator: LossEstimator, batch: Any):
        return loss_estimator.get_loss(batch)

    ## Model Access : example of Loss
    batch = next(iter(dataloader))

    first_batch_loss = compute_loss(
        custom_wrapped_model, {"input": np.array(batch[0]), "output": np.array(batch[1])}
    )  # type: ignore
    logger.info("Loss : %s", first_batch_loss)

    def compute_loss_gradient(loss_grad_estimator: LossGradientEstimator, batch: Any):
        return loss_grad_estimator.get_loss_gradient_wrt_last_layer(batch)

    first_batch_loss_grad = compute_loss_gradient(
        custom_wrapped_model, {"input": np.array(batch[0]), "output": np.array(batch[1])}
    )  # type: ignore
    logger.info("Loss gradients shape : %s", str(first_batch_loss_grad.shape))
