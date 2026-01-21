# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

# pylint: disable=all

from pathlib import Path
from typing import Any, TypeVar

import joblib
import numpy as np
from datasets import Dataset as ArrowDataset
from sklearn.datasets import make_regression
from sklearn.ensemble import RandomForestRegressor
from torch.utils.data import DataLoader

from paname.attacks.mia.shadow_model_mia import ShadowAttackModelMIA
from paname.attacks.mia.utils.local_model_shadow_model_pool import (
    LocalModelShadowModelPool,
    LocalModelShadowModelPoolInfos,
)
from paname.config import _ROOT_PATH
from paname.estimator.base import LossEstimator
from paname.io.dataset import MIADataset
from paname.utils import resampling_strict_half


ScikitBatch = tuple[np.ndarray, np.ndarray]
BatchT = TypeVar("BatchT")
BatchSignalT = TypeVar("BatchSignalT")
Model = Any

################### New objects


class ScikitLocalModelSerializer:
    """Warning, coupling here. Used in user pre-paname model saving & in-paname model loading."""

    def __init__(self, compression: int = 3):
        self.extension = ".joblib"
        self.is_directory = False
        self.compression = compression

    def save(self, model: Any, path: Path) -> None:
        joblib.dump(model, path, compress=self.compression)

    def load(self, path: Path) -> Any:
        return joblib.load(path)


def dataset_factory(dataset, membership) -> MIADataset:

    assert len(dataset[0]) == len(membership)

    X: np.ndarray = dataset[0]  # type: ignore
    y: np.ndarray = dataset[1]  # type: ignore
    dataset = ArrowDataset.from_dict({"x": X, "y": y})
    dataset = dataset.add_column("membership", membership)  # type: ignore
    dataset = MIADataset(dataset)
    return dataset


def dataloader_factory(dataset: MIADataset, batch_size=32):
    def data_collate(batch: Any) -> ScikitBatch:  # TODO type the raw Arrow dataset batch ?
        x_batch = np.stack([item["x"] for item in batch])
        y_batch = np.stack([item["y"] for item in batch])
        return x_batch, y_batch

    arrow_dataset = dataset.huggingface_dataset
    arrow_dataset = arrow_dataset.with_format("numpy")
    return DataLoader(arrow_dataset, batch_size=batch_size, collate_fn=data_collate)  # type: ignore


################### User in its own setup #############################

## User use-case : Target Model

# TODO Bundle experiment not to repeat the first steps ? (But not in the ShadowModelPool MR necessarily)


def scikit_model_factory() -> Any:
    return RandomForestRegressor(max_depth=2, random_state=None, n_estimators=10)


def scikit_train_fn(model, dataset) -> None:
    X, y = dataset
    model.fit(X, y)


scikit_serializer = ScikitLocalModelSerializer()

# Train model
train_dataset = make_regression(random_state=0)
target_model = scikit_model_factory()
scikit_train_fn(target_model, train_dataset)


# We ask user to train OFFLINE shadow model in advance
population_dataset = make_regression(random_state=0)
X_pop, y_pop = population_dataset  # type: ignore

SHADOW_MODEL_PATH_PREFIX = _ROOT_PATH / ".cache" / "scikit_script"  # TODO more specific / handle sale name / hash ?
SHADOW_MODEL_PATH_PREFIX.mkdir(exist_ok=True, parents=True)

N_MODELS = 12
N_POP = len(X_pop)
shadow_indices_list = resampling_strict_half(N_MODELS, N_POP)

shadow_scikit_infos = {}
for i, shadow_indices in enumerate(shadow_indices_list):
    # Train shadow model
    shadow_dataset = X_pop[shadow_indices], y_pop[shadow_indices]  # type: ignore
    shadow_model = scikit_model_factory()
    scikit_train_fn(shadow_model, shadow_dataset)  # Note: in place

    # Save infos and model
    shadow_model_path = SHADOW_MODEL_PATH_PREFIX / f"shadow_model_{i}.pkl"
    scikit_serializer.save(shadow_model, shadow_model_path)
    shadow_scikit_infos[i] = {"path": shadow_model_path, "indices": shadow_indices}
print("Training shadow models done")


################### User builds Adapters to Paname #############################

########## Dataset, Dataset Hash & Dataloader Factory

# Dataset


mia_population_dataset = dataset_factory(population_dataset, [0] * len(population_dataset[0]))
mia_train_dataset = dataset_factory(train_dataset, [1] * len(train_dataset[0]))

# Dataloader Factory
dataloader = dataloader_factory(mia_population_dataset)


########## Model Wrapper (SignalExtractor) for signal access


class ScikitSignalExtractor(LossEstimator):
    """Adapts Scikit Regressor to EstimatorWrapper interface."""

    def __init__(self, model) -> None:
        self.model = model

    def get_loss(self, batch: ScikitBatch) -> np.ndarray:
        x, y = batch
        y_hat = self.model.predict(x)
        # Return squared error per sample
        return (y - y_hat) ** 2


########## Shadow Model Pool (from both Wrapper)


# Build shadow model infos
model_paths = [x["path"].as_posix() for x in shadow_scikit_infos.values()]
membership_indices = [list(x["indices"]) for x in shadow_scikit_infos.values()]
shadow_model_pool_infos = LocalModelShadowModelPoolInfos.from_pretrained_models(
    dataset_name="scikit_regression",
    dataset=mia_population_dataset,
    model_paths=model_paths,
    membership_indices=membership_indices,
)

# Build shadow model pool
shadow_model_pool = LocalModelShadowModelPool(shadow_model_pool_infos, ScikitSignalExtractor, scikit_serializer.load)

# Get signals from pool (e.g. in MIA)
# TODO issues how to ensure this dataset where we query the signals is the one we trained on (pop dataset)


def loss_signal(model: Any, batch: Any) -> np.ndarray:
    return model.get_loss(batch)


loss_signal_0 = shadow_model_pool.query_shadow_models_signal_on_dataset(
    mia_train_dataset, dataloader_factory, loss_signal
)
print(loss_signal_0)


########## Run an Attack


# 2. Instantiate the MIA
attack_model_mia = ShadowAttackModelMIA(
    estimator=ScikitSignalExtractor(target_model),
    shadow_model_pool=shadow_model_pool,
)


attack_model_mia.fit_mia(mia_population_dataset, dataloader_factory)
mia_scores = attack_model_mia.compute_mia_score(mia_train_dataset, dataloader_factory)
print("Attack Model Probabilities (first 10):", mia_scores[:10])
