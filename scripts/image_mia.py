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


def train_model(train_loader, preprocessing=None):

    # Create target model with pre-trained ImageNet weights
    print("Loading pre-trained MobileNetV3...")
    model = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT)
    # Modify the classifier for CIFAR-10 (10 classes instead of ImageNet's 1000)

    input_features = int(model.classifier[0].in_features)  # type: ignore

    model.classifier = nn.Sequential(nn.Linear(input_features, 128), nn.ReLU(), nn.Dropout(0.2), nn.Linear(128, 10))

    # Fine-tune the pre-trained model on CIFAR-10
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.0001)  # Lower LR for fine-tuning

    print("Fine-tuning pre-trained model on CIFAR-10...")
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    model.train()
    for epoch in range(1):  # Quick fine-tuning for demo
        for i, (images, labels) in enumerate(train_loader):
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            print(f"Epoch {epoch}, Step {i}, Loss {loss.item()}")

            if i == 2:
                break

    print("Model fine-tuning complete.")
    return model


if __name__ == "__main__":

    torch.manual_seed(42)
    np.random.seed(42)

    ###### 1. User Entry

    ## Setup Data

    # Download and load CIFAR-10
    transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),  # ImageNet normalization
        ]
    )
    full_train_dataset = datasets.CIFAR10(
        root="./data", train=True, download=True, transform=transform
    )  # TODO do we want to remove transform here ? But at least image must be converted to Tensor
    test_dataset = datasets.CIFAR10(
        root="./data", train=False, download=True, transform=transform
    )  # TODO do we want to remove transform here ? But at least image must be converted to Tensor
    # Data used to train the model (first 25% of data)
    n_samples = len(full_train_dataset)
    train_indices = list(range(n_samples // 2))  # Use 1/2 for target model training
    train_dataset = Subset(full_train_dataset, train_indices)
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)

    # Data used to fit the attach (75% to 100%) (Same distribution, no members)
    attack_fit_indices = list(range(n_samples // 2 + n_samples // 4, n_samples))  # For attack fitting
    # Data used to audit the attack (25% to 75%)
    attack_audit_member_indices = list(range(n_samples // 4, n_samples // 2))[:50]  # 25% to 50% members : first 50
    attack_audit_nonmember_indices = list(range(n_samples // 2 + n_samples // 4, n_samples))[
        :50
    ]  # 50% to 75% Non-members : first 50
    attack_audit_indices = attack_audit_member_indices + attack_audit_nonmember_indices
    I_audit = [True] * len(attack_audit_member_indices) + [False] * len(attack_audit_nonmember_indices)

    ## Setup Model pipeline #TODO should we consider model or full pipelines to audit ?

    # Inference pipeline : Possible Preprocessing and Model (trained on these data)
    model = train_model(train_loader, preprocessing=None)

    # Optional if using shadow :
    train_shadow = train_model

    ###### 2. Paname Adapters

    ## Data Adapters

    from paname.io.dataset import OnMemoryDataset  # TODO rather use LazyDataset here

    dataset_attack_fit = OnMemoryDataset(
        [full_train_dataset[i][0] for i in attack_fit_indices],  # Limit for speed
        [full_train_dataset[i][1] for i in attack_fit_indices],
    )
    dataset_attack_audit = OnMemoryDataset(
        [full_train_dataset[i][0] for i in attack_audit_indices],  # Limit for speed
        [full_train_dataset[i][1] for i in attack_audit_indices],
    )
    dataloader_attack_fit = DataLoader(dataset_attack_fit, batch_size=4, shuffle=False)
    dataloader_attack_audit = DataLoader(dataset_attack_audit, batch_size=4, shuffle=False)

    ## Model Adapters

    # Create a simple PyTorch vision model wrapper
    from paname.estimator.pytorch_vision import PyTorchVisionEstimator

    # /!\ TODO we trust the user to set the preprocessing in a consistent fashion with the training loop
    wrapped_target_model = PyTorchVisionEstimator(
        model,
        preprocessing=None,
        loss_fn=nn.CrossEntropyLoss(reduction="none"),
    )

    ###### 3. Choose and Run Paname Attacks

    from paname.attacks.mia.loss_attack import LossMIA

    loss_mia = LossMIA(wrapped_target_model)
    loss_mia.fit(dataloader_attack_fit)  # Fit the attack (if needed)
    membership_scores_audit = loss_mia.predict(dataloader_attack_audit)

    from paname.metrics import MIAMetrics

    metrics = MIAMetrics(I_audit, membership_scores_audit)

    print("\n=== MIA Results ===")
    print(metrics)
