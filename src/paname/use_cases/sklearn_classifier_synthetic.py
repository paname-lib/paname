"""
Dataset : Sklearn-make-classification synthetic dataset with 5 features, 150 members and 450 non-members.
Target Model : Scikit-learn GradientBoostingClassifier with 30 estimators and max depth of 3.
Fine-tuning : NO
"""

# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

from sklearn.datasets import make_classification
from sklearn.ensemble import GradientBoostingClassifier

from paname.io.dataset import MIADataset
from paname.signal_extraction.model_wrappers.sklearn import ScikitClassifierWrapper
from paname.use_cases.sklearn_helpers import build_mia_dataset_from_x_y_membership, build_sklearn_use_case


_N_SAMPLES = 600
_N_MEMBERS = 150


def _build_dataset() -> MIADataset:
    X, y = make_classification(  # type: ignore
        n_samples=600,
        n_features=20,
        n_informative=10,
        # n_redundant=0,
        # n_repeated=0,
        flip_y=0.2,
        random_state=0,
    )
    membership = [True] * _N_MEMBERS + [False] * (_N_SAMPLES - _N_MEMBERS)
    return build_mia_dataset_from_x_y_membership(X, y, membership)  # type: ignore


SKLEARN_CLASSIFIER_SYNTHETIC = build_sklearn_use_case(
    dataset_name="synthetic-classification",
    model_name="GradientBoostingClassifier",
    model_blueprint=GradientBoostingClassifier(n_estimators=30, max_depth=3, random_state=0),
    wrapper_class=ScikitClassifierWrapper,
    dataset_factory=_build_dataset,
)
