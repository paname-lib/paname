"""
Dataset : Sklearn-make-regression synthetic dataset with 5 features, 150 members and 450 non-members.
Target Model : Scikit-learn GradientBoostingRegressor with 30 estimators and max depth of 3.
Fine-tuning : NO
"""

# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

from sklearn.datasets import make_regression
from sklearn.ensemble import GradientBoostingRegressor

from paname.io.dataset import MIADataset
from paname.signal_extraction.model_wrappers.sklearn import ScikitRegressorWrapper
from use_cases.sklearn_helpers import build_mia_dataset_from_x_y_membership, build_sklearn_use_case


_N_SAMPLES = 600
_N_MEMBERS = 150


def _build_dataset() -> MIADataset:
    result = make_regression(n_samples=600, n_features=5, n_informative=5, noise=10.0, random_state=0)  # type: ignore
    membership = [True] * _N_MEMBERS + [False] * (_N_SAMPLES - _N_MEMBERS)
    X, y = result[:2]  # to avoid pylint worrying about unbalanced tuple unpacking
    return build_mia_dataset_from_x_y_membership(X, y, membership)  # type: ignore


SKLEARN_REGRESSOR_SYNTHETIC = build_sklearn_use_case(
    dataset_name="synthetic-regression",
    model_name="GradientBoostingRegressor",
    model_blueprint=GradientBoostingRegressor(n_estimators=30, max_depth=3, random_state=0),
    wrapper_class=ScikitRegressorWrapper,
    dataset_factory=_build_dataset,
)
