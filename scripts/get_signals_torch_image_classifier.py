# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

# pylint: disable=redefined-outer-name

import json
import logging
import logging.config
from collections.abc import Sequence
from typing import Any

import torch
import torch.nn as nn
import torch.optim as optim
from datasets import Dataset as ArrowDataset
from torch.utils.data import DataLoader
from torch.utils.data import Dataset as TorchDataset
from torch.utils.data import Subset
from torchvision import datasets, transforms
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

from paname.config import _HF_CACHE_DIR, env_config
from paname.estimator.base import BaseEstimator, LossEstimator
from paname.io.dataset import MIADataset


logging.config.dictConfig(json.loads(env_config.logging_conf_str))
logger = logging.getLogger(name="scripts")


TorchBatch = tuple[torch.Tensor, torch.Tensor]
BatchLoss = Sequence[float]
BatchPred = torch.Tensor


class TorchEstimator(LossEstimator[TorchBatch, BatchLoss], BaseEstimator[TorchBatch, BatchPred]):
    def __init__(self, model: torch.nn.Module, loss_fn: torch.nn.Module):
        self.model = model
        self.model.eval()
        self.loss_fn = loss_fn

    def get_loss(self, batch: TorchBatch) -> BatchLoss:
        # batch is a tuple as returned by a torch DataLoader
        x, y = batch
        B = x.shape[0]

        out = self.model(x)
        losses = self.loss_fn(out, y)
        assert losses.shape[0] == B
        return losses.detach().numpy().tolist()

    def get_prediction(self, batch: TorchBatch, **kwargs) -> BatchPred:
        x, _ = batch

        outputs = self.model(x)

        # TODO here, prediction = max probability index: do we want to provide the probability? to make it configurable?
        _, predicted = torch.max(outputs.data, 1)
        return predicted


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
    next(iter(dataloader))

    # Train model
    model = train_custom_wrapped_model(dataloader)

    ######################## USER DEFINED : PANAME ADAPTERS ###############################

    ## Get original dataset as arrow dataset
    (_HF_CACHE_DIR).mkdir(exist_ok=True, parents=True)

    def original_dataset_generator():
        for x, y in original_dataset:  # type: ignore
            yield {"x": x, "y": y}

    arrow_dataset: ArrowDataset = ArrowDataset.from_generator(
        original_dataset_generator, cache_dir=_HF_CACHE_DIR  # type: ignore
    )  # type: ignore
    # Add the membership information
    arrow_dataset = arrow_dataset.map(lambda sample: {"membership": 1})

    # Build Paname MIA Dataset
    dataset = MIADataset(arrow_dataset)

    ## Function to build COMPATIBLE dataloader from arrow dataset
    def user_transform_hf(sample):
        return {"x": [user_transform(x) for x in sample["x"]], "y": sample["y"]}

    def get_dataloader(dataset: MIADataset, user_transform=user_transform_hf, batch_size=32):
        def data_collate(batch: Any) -> TorchBatch:  # TODO type the raw input batch here ?
            return (
                torch.cat([sample["x"].unsqueeze(0) for sample in batch]),
                torch.LongTensor([sample["y"] for sample in batch]),
            )

        # Get the arrow dataset encapsulated in MIADataset
        arrow_dataset = dataset.huggingface_dataset
        arrow_dataset = arrow_dataset.with_transform(user_transform)

        # TODO dataset type incompatibility to FIX
        dataloader = DataLoader(arrow_dataset, batch_size=batch_size, collate_fn=data_collate)  # type: ignore

        return dataloader

    ## Instanciate Target Model Wrapper
    custom_wrapped_model = TorchEstimator(model, loss_fn=nn.CrossEntropyLoss(reduction="none"))

    ########################### MODEL ACCESS  #############################

    # Loss computation only runs on LossEstimator
    def compute_loss(loss_estimator: LossEstimator, batch: Any):
        return loss_estimator.get_loss(batch)

    # Prediction computation
    def compute_prediction(pred_estimator: BaseEstimator, batch: Any):
        return pred_estimator.get_prediction(batch)

    ## Model Access : example of Loss
    batch: TorchBatch = next(iter(dataloader))
    first_batch_loss = compute_loss(custom_wrapped_model, batch)
    logger.info("Loss : %s", first_batch_loss)

    # Exemple of prediction
    first_batch_prediction = compute_prediction(custom_wrapped_model, batch)
    logger.info("Predictions : %s", first_batch_prediction)

    ########################### ORIGINAL DATA ACCESS #############################

    ## Data Access : example of Loss on data points neighbors

    ## Option 1 : neighbors & transforms in dataset

    # neighbor computation (from original data)
    from torchvision.transforms import v2

    transform_neighbor_image = v2.Compose(
        [transforms.Resize((224, 224)), transforms.ToTensor(), v2.RandomHorizontalFlip(p=0.5), transforms.ToPILImage()]
    )

    def build_neighbor(sample):
        sample["x"] = transform_neighbor_image(sample["x"])
        return sample

    dataset_neighbors = MIADataset(dataset.huggingface_dataset.map(build_neighbor, batched=False))

    # dataloader from neighbor dataset
    dataloader_neighbors = get_dataloader(dataset_neighbors, user_transform_hf)
    batch: TorchBatch = next(iter(dataloader_neighbors))
    first_batch_loss = custom_wrapped_model.get_loss(batch)
    logger.info("Loss : %s", first_batch_loss)

    ## Option 2 : dynamically build neighbors in the dataloader

"""
    #### Allow flexibility to work on raw data (e.g. : neighbors)
    from abc import ABC, abstractmethod
    from typing import Generic, Sequence

    from paname.estimator.base import BatchT

    class neighborSampler(ABC, Generic[BatchT]):
        @abstractmethod
        def __call__(self, batch: BatchT) -> BatchT:
            raise NotImplementedError

        def Compose():
            raise NotImplementedError
    """
