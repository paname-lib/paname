# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

import functools
import os

import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from paname.config import _CACHE_PATH
from paname.io.dataset import AIADataset
from paname.signal_extraction.model_wrappers.torch_classifier import TorchClassifierWrapper
from paname.use_case import PanameUseCase


# PyTorch models inherit from torch.nn.Module
class DNN(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, 64)
        self.fc2 = nn.Linear(64, 128)
        self.fc3 = nn.Linear(128, 64)
        self.fc4 = nn.Linear(64, 32)
        self.fc5 = nn.Linear(32, output_dim)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        x = F.relu(self.fc4(x))
        x = self.fc5(x)
        return x


class TorchDataset(Dataset):
    def __init__(self, features, targets):
        self.X = torch.tensor(features.astype(float).to_numpy(), dtype=torch.float32)
        self.y = torch.tensor(targets.astype(float).values, dtype=torch.float32).view(-1, 1)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def train_DNN(dataset):
    y = dataset[dataset.ds.columns[dataset.y_attribute]]
    X = dataset.ds.drop(columns=dataset.ds.columns[dataset.y_attribute])

    torch_ds = TorchDataset(X, y)
    loader = DataLoader(torch_ds, batch_size=64, shuffle=True)

    model = DNN(10, 2)
    loss_fn = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.005)

    EPOCHS = 2

    for epoch in range(EPOCHS):
        running_loss = 0.0
        last_loss = 0.0
        for i, data in enumerate(loader):
            # Every data instance is an input + label pair
            inputs, labels = data

            # Zero your gradients for every batch!
            optimizer.zero_grad()

            # Make predictions for this batch
            outputs = model(inputs)

            # Compute the loss and its gradients
            loss = loss_fn(outputs, labels.long().squeeze())
            loss.backward()

            # Adjust learning weights
            optimizer.step()

            # Gather data and report
            running_loss += loss.item()
            if i % 100 == 99:
                last_loss = running_loss / 100  # loss per batch
                print(f"  batch {i + 1} loss: {last_loss}")
                tb_x = epoch * len(loader) + i + 1
                running_loss = 0.0

    os.makedirs("./models", exist_ok=True)
    torch.save(model.state_dict(), f"./models/DNN_Adult.t")


_SEED = 42
_OUTPUT_DIR = str(_CACHE_PATH / "test-trainer-torch-adult")


@functools.lru_cache(maxsize=1)
def _load_adult_dataset() -> pd.DataFrame:
    df = pd.read_csv("data/Adult_35222.csv")
    for c in df.columns:
        if type(df[c][0]) == str:
            le = LabelEncoder()
            le.fit(df[c])
            for e_c in le.classes_:
                df = df.replace(e_c, le.transform([e_c])[0])
    return df


def _load_audit_dataset() -> AIADataset:
    adult_dataset = _load_adult_dataset()
    columns = list(adult_dataset.columns)

    y_attribute = columns.index("income")
    y_attribute_values = [0, 1]

    sensitive_attributes = [columns.index("marital")]
    sensitive_attributes_values = {sensitive_attributes[0]: [0, 1]}

    return AIADataset(adult_dataset, y_attribute, y_attribute_values, sensitive_attributes, sensitive_attributes_values)


def _dataloader_builder(dataset: AIADataset, batch_size: int = 8) -> DataLoader:
    y = dataset[dataset.ds.columns[dataset.y_attribute]]
    X = dataset.ds.drop(columns=dataset.ds.columns[dataset.y_attribute])

    return tqdm(
        DataLoader(
            TorchDataset(X, y),  # type: ignore
            batch_size=batch_size,
            shuffle=False,
            drop_last=False,
        )
    )


def _load_model_wrapper() -> TorchClassifierWrapper:
    if not os.path.exists(f"./models/DNN_Adult.t"):
        train_DNN(_load_audit_dataset())
    model = DNN(10, 2)
    model.load_state_dict(torch.load(f"./models/DNN_Adult.t"))
    return TorchClassifierWrapper(model, None)


def _load_reference_model_wrapper() -> TorchClassifierWrapper:
    return _load_model_wrapper()


TORCH_ADULT = PanameUseCase(
    name="torch_adult",
    model_wrapper_factory=_load_model_wrapper,
    audit_dataset_factory=_load_audit_dataset,
    dataloader_builder=_dataloader_builder,
    target_model_name="torch",
    reference_model_wrapper_factory=_load_reference_model_wrapper,
)
