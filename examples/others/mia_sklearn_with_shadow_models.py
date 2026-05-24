# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Example: integrate PANAME with user-managed offline shadow models.

This script demonstrates an integration pattern rather than a registered
`PanameUseCase`:

- Original Use-case : the user trains a target model outside the PANAME registry
- Optional additions to improve MIA performance: the user trains and persists shadow models offline
- PANAME is then configured with interfaces for dataset loading, model loading,
  and model wrapping so a shadow-model-based MIA can run

This script serve as an exempla of when shadow model artifacts are managed by the user outside PANAME's standard
benchmark-style use cases. (Note that in-paname shadow model training is not yet supported).
"""

# pylint: disable=all

import pickle
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.datasets import make_classification
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split

from paname.config import _CACHE_PATH, _OUTPUT_PATH
from paname.extraction_techniques.mia.shadow_models.base import ResamplingDetails
from paname.extraction_techniques.mia.shadow_models.local_model import LocalModelShadowModelPool
from paname.extraction_techniques.mia.shokri2017 import ShadowAttackModelMIA
from paname.metrics.mia import MIAResult
from paname.reporting import generate_mia_report
from paname.signal_extraction.extractors import LossExtractor
from paname.signal_extraction.model_wrappers.sklearn import ScikitClassifierWrapper
from paname.utils.resampling import indices_to_mask, resampling_indices_strict_half
from use_cases.sklearn_helpers import _build_offline_calibration_and_audit as split_calibration_audit
from use_cases.sklearn_helpers import build_mia_dataset_from_x_y_membership, sklearn_dataloader_builder


RANDOM_STATE = 42

Model = Any

_N_SHADOW_MODELS = 12


class ScikitLocalModelSerializer:
    """Serialize local sklearn models for offline shadow-model reuse."""

    def save(self, model: Any, path: Path) -> None:
        with open(path, "wb") as f:
            pickle.dump(model, f)

    def load(self, path: Path) -> Any:
        return pickle.load(open(path, "rb"))


def sklearn_model_factory(random_state: int = 0) -> Any:
    return GradientBoostingClassifier(n_estimators=30, max_depth=3, random_state=0)


def sklearn_train_fn(model, dataset) -> None:
    X, y = dataset
    model.fit(X, y)


def main() -> None:

    ########################### USER USE-CASE #############################

    # Dataset used
    X, y = make_classification(  # type: ignore
        n_samples=600,
        n_features=5,
        n_informative=5,
        n_redundant=0,
        n_repeated=0,
        n_classes=10,
        flip_y=0.2,
        random_state=RANDOM_STATE,
    )

    indexes = np.arange(len(X))
    X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
        X, y, indexes, test_size=0.5, random_state=42
    )

    # Step 1: the user trains a target model outside PANAME's registry.
    target_model = sklearn_model_factory()
    sklearn_train_fn(target_model, (X_train, y_train))

    ########################### USER DEFINED : Train Shadow Models for MIAs #############################
    # Allows to run more powerful MIAs (LiRA, RMIA ...)

    # Use non-member (here test split) as a "population dataset", IID but unused for training.
    X_pop, y_pop = X_test, y_test  # type: ignore

    sklearn_serializer = ScikitLocalModelSerializer()

    shadow_model_path_prefix = _CACHE_PATH / "sklearn_script"
    shadow_model_path_prefix.mkdir(exist_ok=True, parents=True)

    n_models = _N_SHADOW_MODELS
    n_pop = len(X_pop)
    shadow_indices_list = resampling_indices_strict_half(n_models, n_pop)

    shadow_sklearn_infos = {}
    for i, shadow_indices in enumerate(shadow_indices_list):
        shadow_dataset = X_pop[shadow_indices], y_pop[shadow_indices]  # type: ignore
        shadow_model = sklearn_model_factory(random_state=i)
        sklearn_train_fn(shadow_model, shadow_dataset)

        shadow_model_path = shadow_model_path_prefix / f"shadow_model_{i}.pkl"
        sklearn_serializer.save(shadow_model, shadow_model_path)
        shadow_sklearn_infos[i] = {"path": shadow_model_path, "indices": shadow_indices}
    print("Training shadow models done")

    ########################### USER DEFINED : Paname Adapters #############################

    # MIADataset : PANAME needs datasets with membership labels.
    membership = [i in idx_train for i in range(len(X))]
    mia_dataset = build_mia_dataset_from_x_y_membership(X, y, membership)  # type: ignore
    # Split between a calibration dataset used to fit the MIA, and an audit dataset used to compute MIA success metrics.
    calibration_dataset, audit_dataset = split_calibration_audit(mia_dataset)

    # ShadowModelPool : PANAME needs to know where shadow models live and which samples were used to train each one.
    model_paths = [x["path"] for x in shadow_sklearn_infos.values()]
    membership_masks = [indices_to_mask(list(x["indices"]), n_pop) for x in shadow_sklearn_infos.values()]
    resampling_details = ResamplingDetails(membership_masks=membership_masks)

    shadow_model_pool = LocalModelShadowModelPool(
        resampling_details=resampling_details,
        model_paths=model_paths,
        model_wrapper=ScikitClassifierWrapper,
        model_loader=sklearn_serializer.load,
    )

    # Instantiate model_wrapper to access signals (on model+data batch)
    model_wrapper = ScikitClassifierWrapper(target_model)

    ########################### RUN Shadow Model MIA #############################

    # With interfaces in place, the MIA can be instantiated normally.
    mia = ShadowAttackModelMIA(
        model_wrapper=model_wrapper,  # type: ignore
        shadow_model_pool=shadow_model_pool,
        signal_extractor=LossExtractor(),
    )

    from paname.extraction_techniques.mia.calibrated_likelihood_mia import CalibratedLikelihoodMIA
    from paname.extraction_techniques.mia.ratio_calibration import RatioCalibration

    mia = CalibratedLikelihoodMIA(
        model_wrapper=model_wrapper,  # type: ignore
        shadow_model_pool=shadow_model_pool,
        calibration_strategy=RatioCalibration(),
        name="RMIA",
    )

    # fit the attack on the calibration data, then score the member dataset.
    mia.fit_mia(calibration_dataset, sklearn_dataloader_builder)
    mia_scores = mia.compute_mia_score(audit_dataset, sklearn_dataloader_builder)
    print("Binary classifier probabilities (first 10):", mia_scores[:10])

    # Step 7 generate report
    membership_audit = np.array(audit_dataset["membership"])
    mia_result = MIAResult(membership_audit, mia_scores)

    print(f"AUC : {mia_result.metrics['AUC']}")

    md_path = generate_mia_report(
        results={
            "ShadowAttackModelMIA (Logits)": mia_result,
        },
        output_dir=_OUTPUT_PATH,
        title="MIA Report — Synthetic Classification",
        generated_by="Some entity name",
        model_wrapper=type(model_wrapper).__name__,
        target_model_name=type(target_model).__name__,
        random_state=RANDOM_STATE,
    )

    print(f"Report saved at {md_path}")


if __name__ == "__main__":
    main()
