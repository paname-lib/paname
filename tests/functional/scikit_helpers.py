# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

from typing import Any, Sequence

import numpy as np
from torch.utils.data import DataLoader

from paname.io.dataset import MIADataset
from paname.signal_extraction.estimators.base import LabelEstimator, LossEstimator


ScikitBatch = tuple[np.ndarray, np.ndarray]
BatchLoss = Sequence[float]
BatchLabels = np.ndarray

### Data Helpers


def build_scikit_dataloader(
    dataset: MIADataset,
    batch_size: int = 32,
    shuffle: bool = False,
    drop_last: bool = False,
) -> DataLoader:
    """DataLoader for Scikit Batch loading in tests."""

    def collate(batch: Any) -> ScikitBatch:
        x_batch = np.array([item["x"] for item in batch])
        y_batch = np.array([item["y"] for item in batch])
        return x_batch, y_batch

    arrow_ds = dataset.huggingface_dataset
    return DataLoader(
        arrow_ds,  # type: ignore
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        collate_fn=collate,
    )


def build_mia_dataset_from_x_y(X: np.ndarray, y: np.ndarray, n_samples: int, n_members: int):
    membership = [1] * n_members + [0] * (n_samples - n_members)
    from datasets import Dataset as ArrowDataset

    dataset = ArrowDataset.from_dict({"x": X, "y": y})
    # Add the membership information and build the MIADataset
    dataset = dataset.add_column("membership", membership)
    dataset = MIADataset(dataset)
    return dataset


def get_x_y_from_mia_dataset(mia_dataset: MIADataset):
    X = np.stack(mia_dataset.huggingface_dataset.with_format("numpy")["x"])
    y = np.stack(mia_dataset.huggingface_dataset.with_format("numpy")["y"])
    return X, y


### Data / Classification Helpers


def build_classification_mia_dataset(
    n_samples: int, n_members: int, n_features: int, n_informative: int, random_state: int
):
    """MIADataset with first half members then second half non-members."""
    from sklearn.datasets import make_classification

    X, y = make_classification(
        n_samples=n_samples,
        n_features=n_features,
        random_state=random_state,
        n_informative=n_informative,
        n_redundant=0,
        n_repeated=0,
        flip_y=0.2,
    )

    return build_mia_dataset_from_x_y(X, y, n_samples, n_members)  # type: ignore


### Data / Regression Helpers


def build_regression_mia_dataset(n_samples: int, n_members: int, n_features: int, random_state: int):
    """MIADataset with first half members then second half non-members."""
    from sklearn.datasets import make_regression

    X, y = make_regression(  # type: ignore
        n_samples=n_samples, n_features=n_features, noise=0, random_state=random_state
    )
    return build_mia_dataset_from_x_y(X, y, n_samples, n_members)  # type: ignore


######################## Models ##########################

# TODO These can be removed when scikit is handled natively in src/paname/estimators

#### Regression


class ScikitRegressorWrapper(LossEstimator[ScikitBatch, BatchLoss]):
    def __init__(self, model):
        self.model = model

    def get_loss(self, batch: ScikitBatch) -> BatchLoss:
        """Assumes a batch is consistent with an iteration yield of the associated dataloader.
        User choose what is loss."""

        x, y = batch
        y_hat = self.model.predict(x)
        return (y - y_hat) ** 2


#### Classification


class ScikitClassifierWrapper(LossEstimator[ScikitBatch, BatchLoss], LabelEstimator[ScikitBatch, BatchLabels]):

    def __init__(self, model):
        self.model = model

    def get_loss(self, batch: ScikitBatch) -> BatchLoss:
        """Per-sample negative log-likelihood of true labels"""
        x, y = batch
        proba = self.model.predict_proba(x)
        eps = 1e-12
        true_class_proba = proba[np.arange(len(y)), y.astype(int)]
        return -np.log(np.clip(true_class_proba, eps, None))

    def get_predicted_label(self, batch: ScikitBatch) -> BatchLabels:
        """Per-sample predicted labels"""

        x, _ = batch
        predicted_label = self.model.predict(x)
        return predicted_label

    def get_true_label(self, batch: ScikitBatch) -> BatchLabels:
        """Per-sample predicted labels"""

        _, y = batch
        return y
