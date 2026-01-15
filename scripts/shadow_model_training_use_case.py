# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

# pylint: disable=all

from typing import Any, TypeVar

import joblib
import numpy as np
from datasets import Dataset as ArrowDataset
from sklearn.datasets import make_regression
from sklearn.ensemble import RandomForestRegressor
from torch.utils.data import DataLoader

from paname.io.dataset import MIADataset


ScikitBatch = tuple[np.ndarray, np.ndarray]
BatchT = TypeVar("BatchT")
BatchSignalT = TypeVar("BatchSignalT")


################### User in its own setup #############################

## User use-case : Target Model


def scikit_model_factory() -> Any:
    return RandomForestRegressor(max_depth=2, random_state=None, n_estimators=10)


def scikit_train_fn(model, dataset) -> None:
    X, y = dataset
    model.fit(X, y)


def scikit_save(model, path):
    joblib.dump(model, path)


def scikit_load(path):
    loaded = joblib.load(path)
    return loaded
    # Joblib load returns a NEW object. If wrappers :
    # We must update the 'model' shell in-place to keep the reference valid.
    # model.__dict__.update(loaded.__dict__)


# Train model
train_dataset = make_regression(random_state=0)
target_model = scikit_model_factory()
target_model = scikit_train_fn(target_model, train_dataset)


# User trains OFFLINE shadow model in advance

population_dataset = make_regression(random_state=0)
X_pop, y_pop = population_dataset

from paname.config import _ROOT_PATH


SHADOW_MODEL_PATH_PREFIX = _ROOT_PATH / ".cache" / "scikit_script"  # TODO more specific / handle sale name / hash ?
SHADOW_MODEL_PATH_PREFIX.mkdir(exist_ok=True, parents=True)
shadow_scikit_infos = {}
for i in range(12):
    # TODO rather sampling each sample in half of models
    shadow_indices = np.sort(np.random.choice(len(population_dataset[0]), 50))
    shadow_dataset = X_pop[shadow_indices], y_pop[shadow_indices]
    shadow_model = scikit_model_factory()
    scikit_train_fn(shadow_model, shadow_dataset)  # in place

    # Save infos and model
    shadow_model_path = SHADOW_MODEL_PATH_PREFIX / f"shadow_model_{i}.pkl"
    scikit_save(shadow_model, shadow_model_path)
    shadow_scikit_infos[i] = {"path": shadow_model_path, "indices": shadow_indices}

print("Training shadow models done")


################### User builds Adapters to Paname #############################

########## Wrapper & Dataloader

X_train: np.ndarray = train_dataset[0]  # type: ignore
y_train: np.ndarray = train_dataset[1]  # type: ignore

# Arrow Dataset Tabular
dataset = ArrowDataset.from_dict({"x": X_train, "y": y_train})
# Add the membership information and build the MIADataset
dataset = dataset.map(lambda sample: {"membership": 1})
dataset = MIADataset(dataset)


# Function to build dataloader (returns X,y tuples)
def get_dataloader(dataset: MIADataset, batch_size=32):
    def data_collate(batch: Any) -> ScikitBatch:  # TODO type the raw Arrow dataset batch ?
        x_batch = np.stack([item["x"] for item in batch])
        y_batch = np.stack([item["y"] for item in batch])
        return x_batch, y_batch

    arrow_dataset = dataset.huggingface_dataset
    arrow_dataset = arrow_dataset.with_format("numpy")
    return DataLoader(arrow_dataset, batch_size=batch_size, collate_fn=data_collate)  # type: ignore


dataloader = get_dataloader(dataset)


########## Shadow Model Pool

import json
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np


@dataclass
class ShadowModelPoolInfos:
    """
    Encapsulates the state of a Shadow Model Pool.
    Acts as the 'Registry' containing paths and training indices.

    #TODO is this object ncessary ?
    #TODO add a fingerprint/hash of the dataset to ensure consistency ? Or a t leasst name/metadata ?
    #TODO list of indices or mask ?
    """

    model_paths: List[str] = field(default_factory=list)
    membership_indices: List[np.ndarray] = field(default_factory=list)

    # TODO add fefault json load/save

    def __post_init__(self):
        """Validation to ensure data consistency."""
        if len(self.model_paths) != len(self.membership_indices):
            raise ValueError(
                f"Registry Mismatch: {len(self.model_paths)} paths vs " f"{len(self.membership_indices)} index sets."
            )

    def add_model(self, path: str, indices: np.ndarray):
        """Helper to register a new model."""
        self.model_paths.append(path)
        self.membership_indices.append(indices)


class ScikitWrapper:
    """Adapts Scikit Regressor to EstimatorWrapper interface."""

    def __init__(self, model) -> None:
        self.model = model

    def get_loss(self, batch: ScikitBatch) -> np.ndarray:
        x, y = batch
        y_hat = self.model.predict(x)
        # Return squared error per sample
        return (y - y_hat) ** 2


class ShadowModelPool:

    def __init__(self, shadow_model_pool_infos: ShadowModelPoolInfos):
        # TODO LATER : native fit when user trainig loop is provided ?
        self.shadow_model_pool_infos = shadow_model_pool_infos

    def _load_model(self, i):
        raw_model = scikit_load(self.shadow_model_pool_infos.model_paths[i])
        wrapped_model = ScikitWrapper(raw_model)  # TODO should be parametrizable
        return wrapped_model

    def query_model_signal_on_dataset(self, i, dataloader, signal_extractor_fn) -> np.ndarray:
        """
        Note : On dataset/dataloader rather than batch because loading model can be time consuming.

        # TODO checking name/hash of dataloader/dataset is it useful ?
        # TODO where wrapper ?
        # TODO for a specific model or all model ?
        # TODO cache signals when big ?
        # TODO lazy wrapper for now

        Returns :
            np.ndarray of shape (dataset length, signal_dimension)
        """

        wrapped_model = self._load_model(i)

        # compute mia score for each batch separately
        batch_scores = [signal_extractor_fn(wrapped_model, batch) for batch in dataloader]

        # Concatenate batches
        return np.concatenate(batch_scores)


# Build shadow model infos
shadow_model_pool_infos = ShadowModelPoolInfos()
for shadow_info in shadow_scikit_infos.values():
    shadow_path, shadow_indices = shadow_info["path"], shadow_info["indices"]
    shadow_model_pool_infos.add_model(shadow_path, shadow_indices)


shadow_model_pool = ShadowModelPool(shadow_model_pool_infos)

from paname.estimator.base import LossEstimator


def compute_loss(loss_estimator: LossEstimator, batch: Any):
    return loss_estimator.get_loss(batch)


loss_signal_0 = shadow_model_pool.query_model_signal_on_dataset(0, dataloader, compute_loss)
loss_signal_1 = shadow_model_pool.query_model_signal_on_dataset(1, dataloader, compute_loss)
