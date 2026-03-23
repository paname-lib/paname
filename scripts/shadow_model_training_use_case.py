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

from paname.config import _ROOT_PATH
from paname.extraction_techniques.mia.shadow_models.base import ResamplingDetails
from paname.extraction_techniques.mia.shadow_models.local_model import LocalModelShadowModelPool
from paname.extraction_techniques.mia.shokri2017 import ShadowAttackModelMIA
from paname.io.dataset import MIADataset
from paname.signal_extraction.extractors import LossExtractor
from paname.signal_extraction.model_wrappers.base import LossModelWrapper
from paname.utils.resampling import indices_to_mask, resampling_indices_strict_half


ScikitBatch = tuple[np.ndarray, np.ndarray]
BatchT = TypeVar("BatchT")
BatchSignalT = TypeVar("BatchSignalT")
Model = Any

# TODO Bundle the experiments to factorize running attacks ?


################### I. User in its own setup #############################


# User functions
class ScikitLocalModelSerializer:
    """Warning, a bit of coupling here. Used in user pre-paname model saving & in-paname model loading."""

    def __init__(self, compression: int = 3):
        self.extension = ".joblib"
        self.is_directory = False
        self.compression = compression

    def save(self, model: Any, path: Path) -> None:
        joblib.dump(model, path, compress=self.compression)

    def load(self, path: Path) -> Any:
        return joblib.load(path)


def scikit_model_factory(random_state: int = 0) -> Any:
    return RandomForestRegressor(max_depth=2, random_state=random_state, n_estimators=10)


def scikit_train_fn(model, dataset) -> None:
    X, y = dataset
    model.fit(X, y)


## User use-case : Target Model

scikit_serializer = ScikitLocalModelSerializer()

# Train model
train_dataset = make_regression(random_state=0)
target_model = scikit_model_factory()
scikit_train_fn(target_model, train_dataset)

# We ask user to train OFFLINE shadow model in advance
population_dataset = make_regression(random_state=42)
X_pop, y_pop = population_dataset  # type: ignore

SHADOW_MODEL_PATH_PREFIX = _ROOT_PATH / ".cache" / "scikit_script"  # TODO more specific / handle sale name / hash ?
SHADOW_MODEL_PATH_PREFIX.mkdir(exist_ok=True, parents=True)

N_MODELS = 12
N_POP = len(X_pop)
shadow_indices_list = resampling_indices_strict_half(N_MODELS, N_POP)

shadow_scikit_infos = {}
for i, shadow_indices in enumerate(shadow_indices_list):
    # Train shadow model
    shadow_dataset = X_pop[shadow_indices], y_pop[shadow_indices]  # type: ignore
    shadow_model = scikit_model_factory(random_state=i)
    scikit_train_fn(shadow_model, shadow_dataset)  # Note: in place

    # Save infos and model
    shadow_model_path = SHADOW_MODEL_PATH_PREFIX / f"shadow_model_{i}.pkl"
    scikit_serializer.save(shadow_model, shadow_model_path)
    shadow_scikit_infos[i] = {"path": shadow_model_path, "indices": shadow_indices}
print("Training shadow models done")


################### II. User builds Adapters to Paname #############################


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


########## Dataset, Dataset Hash & Dataloader Factory

# Dataset
mia_population_dataset = dataset_factory(population_dataset, [0] * len(population_dataset[0]))
mia_train_dataset = dataset_factory(train_dataset, [1] * len(train_dataset[0]))


########## III. Shadow Model Pool (from both Wrapper)

## Model Wrapper (SignalExtractor) for signal access


class ScikitSignalExtractor(LossModelWrapper):
    """Adapts Scikit Regressor to ModelWrapperWrapper interface."""

    def __init__(self, model) -> None:
        self.model = model

    def get_loss(self, batch: ScikitBatch) -> np.ndarray:
        x, y = batch
        y_hat = self.model.predict(x)
        # Return squared error per sample
        return (y - y_hat) ** 2


# Build shadow model infos from the already trained models
model_paths = [x["path"] for x in shadow_scikit_infos.values()]
membership_masks = [indices_to_mask(list(x["indices"]), N_POP) for x in shadow_scikit_infos.values()]
resampling_details = ResamplingDetails(membership_masks=membership_masks)

# Build shadow model pool from ResamplingDetails + model loader + model wrapper
shadow_model_pool = LocalModelShadowModelPool(
    resampling_details=resampling_details,
    model_paths=model_paths,
    model_wrapper=ScikitSignalExtractor,
    model_loader=scikit_serializer.load,
)

########## Run a MIA

# Instantiate the MIA
mia = ShadowAttackModelMIA(
    model_wrapper=ScikitSignalExtractor(target_model),
    shadow_model_pool=shadow_model_pool,
    signal_extractor=LossExtractor(),
)

# Fit MIA
mia.fit_mia(mia_population_dataset, dataloader_factory)

# Run MIA
mia_scores = mia.compute_mia_score(mia_train_dataset, dataloader_factory)
print("Binary classifier Probabilities (first 10):", mia_scores[:10])
