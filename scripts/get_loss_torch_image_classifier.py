# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

import json
import logging
import logging.config
from typing import Sequence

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


TorchBatchT = tuple[torch.Tensor, torch.Tensor]
TorchBatchLossT = Sequence[float]


class TorchLossEstimator(LossEstimator[TorchBatchT, TorchBatchLossT]):
    def __init__(self, model: torch.nn.Module, loss_fn: torch.nn.Module):
        self.model = model
        self.model.eval()
        self.loss_fn = loss_fn

    def get_loss(self, batch: TorchBatchT) -> TorchBatchLossT:
        # batch is a tuple as returned by a torch DataLoader
        x, y = batch
        B = x.shape[0]

        out = self.model(x)
        losses = self.loss_fn(out, y)
        assert losses.shape[0] == B
        return losses.detach().numpy().tolist()


def train_target_model(dataloader: torch.utils.data.DataLoader) -> nn.Module:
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



if __name__ == "__main__":

    ########################### USER USE-CASE #############################

    # Preprocessing
    user_transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ]
    )
    # Instanciate Dataset (with preprocessing) and create dataloader
    cifar10_dataset = datasets.CIFAR10(root="./data", train=True, download=True, transform=user_transform)
    train_indices = list(range(len(cifar10_dataset) // 100))
    dataset = Subset(cifar10_dataset, train_indices)
    dataloader = DataLoader(dataset, batch_size=32)

    # Train model
    model = train_target_model(dataloader)

    ########################### USER DEFINED : Paname Adapters #############################

    target_model = TorchLossEstimator(model, loss_fn=nn.CrossEntropyLoss(reduction="none"))
    batch: TorchBatchT = next(iter(dataloader))
    first_batch_loss = target_model.get_loss(batch)
    logger.info(f"Loss : {first_batch_loss}")
