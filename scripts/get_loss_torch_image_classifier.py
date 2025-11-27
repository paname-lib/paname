# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from typing import Tuple

def train_target_model(train_loader):
    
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
        for i, (images, labels) in enumerate(train_loader):
            optimizer.zero_grad()
            outputs = base_model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            print(f"Epoch {epoch}, Step {i}, Loss {loss.item()}")
    print("Model fine-tuning complete.")
    
    return base_model


class PyTorchVisionEstimator:
    def __init__(self, model, loss_fn):
        self.model = model
        self.loss_fn = loss_fn

    def get_loss(self, batch: Tuple[np.ndarray]) -> np.ndarray:
        """ Assumes a batch is consistent with an iteration yield of the associated dataloader """
        
        self.model.eval()
        x, y = batch
        outputs = self.model(x)
        losses = self.loss_fn(outputs, y)
        
        return losses.detach().numpy()


if __name__ == "__main__":
    
    ########################### USER USE-CASE #############################
    
    # Preprocessing (In Dataset)
    transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),  
        ]
    )
    
    # Instanciate Dataset (With preprocessing) then dataloader
    cifar10_dataset = datasets.CIFAR10(root="./data", train=True, download=True, transform=transform)  
    train_indices = list(range(len(cifar10_dataset) // 100))  # Use 1% for target model training
    TRAIN_DATASET = Subset(cifar10_dataset, train_indices)
    TRAIN_LOADER = DataLoader(TRAIN_DATASET, batch_size=32)

    # Model
    model = train_target_model(TRAIN_LOADER)
    
    ########################### USER DEFINED : Paname Adapters #############################

    # /!\ It assumes PyTorchVisionEstimator.get_loss(batch) handles batches from the DATALOADER

    # Instanciate Model Wrapper
    wrapped_target_model = PyTorchVisionEstimator(model, loss_fn=nn.CrossEntropyLoss(reduction="none"))
    
    
    ########################### RUN get_loss #############################
    
    # Compute the get_loss
    batch = next(iter(TRAIN_LOADER))
    loss = wrapped_target_model.get_loss(batch)
    
    print(f"Loss : {loss}")
