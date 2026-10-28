# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

from tqdm import tqdm
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier

from paname.io.dataset import MIADataset
from paname.io.sklearn import make_dataloader_builder_sklearn, make_mia_dataset_sklearn
from paname.signal_extraction.model_wrappers.sklearn import ScikitClassifierWrapper
from use_cases.sklearn_helpers import build_sklearn_use_case

_N_SAMPLES = 1_000_000

def _build_dataset() -> MIADataset:
    X, y = make_classification(n_samples=_N_SAMPLES, n_features=100, random_state=0)
    return make_mia_dataset_sklearn(
        X_train=X[:_N_SAMPLES//2], y_train=y[:_N_SAMPLES//2],
        X_test=X[_N_SAMPLES//2:], y_test=y[_N_SAMPLES//2:])

SKLEARN_CLASSIFIER_1M = build_sklearn_use_case(
    dataset_name="random_forest_1m",
    model_name="RandomForestClassifier",
    model_blueprint=RandomForestClassifier(n_estimators=100, verbose=50),
    wrapper_class=ScikitClassifierWrapper,
    dataset_factory=_build_dataset,
    n_shadow_models=10,
)