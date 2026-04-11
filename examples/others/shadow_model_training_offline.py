# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Example: integrate PANAME with user-managed offline shadow models.

This script demonstrates an integration pattern rather than a registered
`PanameUseCase`:

- the user trains a target model outside the PANAME registry
- the user trains and persists shadow models offline
- PANAME is then configured with interfaces for dataset loading, model loading,
  and model wrapping so a shadow-model-based MIA can run

Use this as a reference when shadow model artifacts already exist or must be
managed by the user outside PANAME's standard benchmark-style use cases.
"""

# pylint: disable=all

from pathlib import Path
from typing import Any, TypeVar

import joblib
import numpy as np
from datasets import Dataset as ArrowDataset
from sklearn.datasets import make_regression
from sklearn.ensemble import RandomForestRegressor

from paname.config import _ROOT_PATH
from paname.extraction_techniques.mia.shadow_models.base import ResamplingDetails
from paname.extraction_techniques.mia.shadow_models.local_model import LocalModelShadowModelPool
from paname.extraction_techniques.mia.shokri2017 import ShadowAttackModelMIA
from paname.io.dataset import MIADataset
from paname.signal_extraction.extractors import LossExtractor
from paname.signal_extraction.model_wrappers.sklearn import ScikitRegressorWrapper
from paname.use_cases.sklearn_helpers import sklearn_dataloader_builder
from paname.utils.resampling import indices_to_mask, resampling_indices_strict_half


BatchT = TypeVar("BatchT")
BatchSignalT = TypeVar("BatchSignalT")
Model = Any


def build_uniform_membership_mia_dataset(X: np.ndarray, y: np.ndarray, membership_value: int):
    dataset = ArrowDataset.from_dict({"x": X, "y": y})
    membership = [membership_value] * len(X)
    dataset = dataset.add_column("membership", membership)
    return MIADataset(dataset)


class ScikitLocalModelSerializer:
    """Serialize local scikit models for offline shadow-model reuse."""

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


def main() -> None:

    ########################### USER USE-CASE #############################

    # Step 1: the user trains a target model outside PANAME's registry.
    train_dataset = make_regression(random_state=0)
    target_model = scikit_model_factory()
    scikit_train_fn(target_model, train_dataset)

    # Step 2: the user also trains and persists shadow models offline.
    population_dataset = make_regression(random_state=42)
    X_pop, y_pop = population_dataset  # type: ignore

    ########################### USER DEFINED : Train Shadow Models for MIAs #############################

    scikit_serializer = ScikitLocalModelSerializer()

    shadow_model_path_prefix = _ROOT_PATH / ".cache" / "scikit_script"
    shadow_model_path_prefix.mkdir(exist_ok=True, parents=True)

    n_models = 12
    n_pop = len(X_pop)
    shadow_indices_list = resampling_indices_strict_half(n_models, n_pop)

    shadow_scikit_infos = {}
    for i, shadow_indices in enumerate(shadow_indices_list):
        shadow_dataset = X_pop[shadow_indices], y_pop[shadow_indices]  # type: ignore
        shadow_model = scikit_model_factory(random_state=i)
        scikit_train_fn(shadow_model, shadow_dataset)

        shadow_model_path = shadow_model_path_prefix / f"shadow_model_{i}.pkl"
        scikit_serializer.save(shadow_model, shadow_model_path)
        shadow_scikit_infos[i] = {"path": shadow_model_path, "indices": shadow_indices}
    print("Training shadow models done")

    ########################### USER DEFINED : Paname Adapters #############################

    # Step 3: PANAME needs datasets with membership labels.
    # Here the population split contains non-members only, while the audit split
    # contains members only.
    X_train, y_train = train_dataset  # type: ignore
    mia_population_dataset = build_uniform_membership_mia_dataset(X_pop, y_pop, membership_value=0)  # type: ignore
    mia_train_dataset = build_uniform_membership_mia_dataset(X_train, y_train, membership_value=1)  # type: ignore

    # Step 4: PANAME needs to know where shadow models live and which samples
    # were used to train each one.
    model_paths = [x["path"] for x in shadow_scikit_infos.values()]
    membership_masks = [indices_to_mask(list(x["indices"]), n_pop) for x in shadow_scikit_infos.values()]
    resampling_details = ResamplingDetails(membership_masks=membership_masks)

    shadow_model_pool = LocalModelShadowModelPool(
        resampling_details=resampling_details,
        model_paths=model_paths,
        model_wrapper=ScikitRegressorWrapper,
        model_loader=scikit_serializer.load,
    )

    # TODO optional : register to Paname Use Case registry for better
    # integration with Paname's evaluation and reporting tools.

    ########################### RUN Shadow Model MIA #############################

    # Step 5: once interfaces are in place, the MIA can be instantiated normally.
    mia = ShadowAttackModelMIA(
        model_wrapper=ScikitRegressorWrapper(target_model),  # type: ignore
        shadow_model_pool=shadow_model_pool,
        signal_extractor=LossExtractor(),
    )

    # Step 6: fit the attack on the population data, then score the member
    # dataset.
    mia.fit_mia(mia_population_dataset, sklearn_dataloader_builder)
    mia_scores = mia.compute_mia_score(mia_train_dataset, sklearn_dataloader_builder)
    print("Binary classifier probabilities (first 10):", mia_scores[:10])


if __name__ == "__main__":
    main()
