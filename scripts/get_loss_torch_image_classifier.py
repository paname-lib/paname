# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

import json
import logging
import logging.config
from typing import Any, TypedDict

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

from paname.config import env_config
from paname.estimator.base import LossEstimator


logging.config.dictConfig(json.loads(env_config.logging_conf_str))
logger = logging.getLogger(name="scripts")


def train_target_model(dataloader):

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
            logging.info(f"Epoch {epoch}, Step {i}, Loss {loss.item()}")
    logging.info("Model fine-tuning complete.")

    return base_model


# TODO should it be used also in the train / train_shadow / finetune function to get the model ?
class PyTorchVisionEstimatorDataBatchFormat(TypedDict):
    inputs: torch.Tensor
    labels: torch.Tensor


class PyTorchVisionEstimator(LossEstimator):
    def __init__(self, model, loss_fn):
        self.model = model
        self.loss_fn = loss_fn

    def get_loss(self, batch: PyTorchVisionEstimatorDataBatchFormat) -> np.ndarray:
        """Assumes a batch is consistent with an iteration yield of the associated dataloader"""

        self.model.eval()
        x, y = batch
        outputs = self.model(x)
        losses = self.loss_fn(outputs, y)

        return losses.detach().numpy()


if __name__ == "__main__":

    ########################### USER USE-CASE #############################

    # Preprocessing (In Dataset)
    user_transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ]
    )

    # Instanciate Dataset (With preprocessing) then dataloader
    cifar10_dataset = datasets.CIFAR10(root="./data", train=True, download=True, transform=user_transform)
    train_indices = list(range(len(cifar10_dataset) // 100))  # Use 1% for target model training
    user_dataset = Subset(cifar10_dataset, train_indices)
    user_dataloader = DataLoader(user_dataset, batch_size=32)

    # Model
    user_classifier_model = train_target_model(user_dataloader)

    ########################### USER DEFINED : Paname Adapters #############################

    # /!\ It assumes PyTorchVisionEstimator.get_loss(batch) handles batches from the DATALOADER

    # Instanciate Model Wrapper
    custom_wrapped_model = PyTorchVisionEstimator(user_classifier_model, loss_fn=nn.CrossEntropyLoss(reduction="none"))

    ########################### RUN get_loss #############################

    # Loss computation only runs on LossEstimator
    def compute_loss(loss_estimator: LossEstimator, batch: Any):
        return loss_estimator.get_loss(batch)

    # Compute the get_loss
    first_batch: PyTorchVisionEstimatorDataBatchFormat = next(iter(user_dataloader))
    first_batch_loss = compute_loss(custom_wrapped_model, first_batch)
    logger.info(f"Loss : {first_batch_loss}")
