# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

"""Example: integrate PANAME with user-managed offline shadow models.

This script demonstrates an integration pattern rather than a registered
`PanameUseCase`:

- Original Use-case : the user trains a target model outside the PANAME registry 
- Optional additions to improve MIA performance: the user trains and persists shadow models offline
- PANAME is then configured with adapters for dataset loading, model loading,
  and model wrapping so a shadow-model-based MIA can run

This script serve as an exempla of when shadow model artifacts are managed by the user outside PANAME's standard
benchmark-style use cases. (Note that in-paname shadow model training is not yet supported).
"""

# pylint: disable=all

from pathlib import Path
from typing import Any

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
from paname.utils.resampling import indices_to_mask, resampling_indices_strict_half
from paname.metrics.mia import MIAResult
from paname.reporting import generate_mia_report

from paname.use_cases.sklearn_helpers import _build_offline_calibration_and_audit as split_calibration_audit

from paname.use_cases.sklearn_helpers import sklearn_dataloader_builder, build_mia_dataset_from_x_y

RANDOM_STATE = 42

Model = Any

def build_dataset(seed):
    X, y = make_classification(  # type: ignore
        n_samples=600,
        n_features=5,
        n_informative=5,
        n_redundant=0,
        n_repeated=0,
        flip_y=0.2,
        random_state=seed,
    )
    return X, y 
mia_dataset = build_mia_dataset_from_x_y(X, y, 300, 300)
calibration_dataset, audit_dataset = split_calibration_audit(mia_dataset)




class ScikitLocalModelSerializer:
    """Serialize local scikit models for offline shadow-model reuse."""

    def __init__(self):
        self.extension = ".joblib"

    def save(self, model: Any, path: Path) -> None:
        joblib.dump(model, path)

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
    train_dataset = build_dataset(random_state=RANDOM_STATE)
    target_model = scikit_model_factory()
    scikit_train_fn(target_model, train_dataset)

    # Step 2: the user also trains and persists shadow models offline.
    population_dataset = build_dataset(random_state=RANDOM_STATE+1)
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
    
    # Instantiate model_wrapper to access signals (on model+data)
    model_wrapper = ScikitRegressorWrapper(target_model)

    ########################### RUN Shadow Model MIA #############################

    # Step 5: once adapters are in place, the MIA can be instantiated normally.
    mia = ShadowAttackModelMIA(
        model_wrapper=model_wrapper,  # type: ignore
        shadow_model_pool=shadow_model_pool,
        signal_extractor=LossExtractor(),
    )

    # Step 6: fit the attack on the population data, then score the member
    # dataset.
    mia.fit_mia(mia_population_dataset, sklearn_dataloader_builder)
    mia_scores = mia.compute_mia_score(mia_train_dataset, sklearn_dataloader_builder)
    print("Binary classifier probabilities (first 10):", mia_scores[:10])


    # Step 7 generate report
    membership_audit = np.array(mia_train_dataset["membership"])
    mia_result = MIAResult(membership_audit, mia_scores)

    
    OUTPUT_DIR = _ROOT_PATH / "output"
    
    md_path = generate_mia_report(
        results={
            "ShadowAttackModelMIA (Logits)": mia_result,
        },
        output_dir=OUTPUT_DIR,
        title="MIA Report — Synthetic Classification",
        generated_by="Some entity name",
        model_wrapper=type(model_wrapper).__name__,
        target_model_name=type(target_model).__name__,
        random_state=RANDOM_STATE,
    )

if __name__ == "__main__":
    main()
