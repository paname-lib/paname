"""
Dataset : OpenML Adult (Census Income) dataset — binary classification (income >50K / <=50K).
Target Model : Scikit-learn GradientBoostingClassifier with 100 estimators and max depth of 5.
Fine-tuning : NO

uv run python scripts/run_mia.py run-mia --use-case-name SKLEARN_OPENML_ADULT --mias Loss
"""

# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.datasets import fetch_openml
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder

from paname.io.dataset import MIADataset
from paname.signal_extraction.model_wrappers.sklearn import ScikitClassifierWrapper
from paname.use_cases.sklearn_helpers import build_mia_dataset_from_x_y_membership, build_sklearn_use_case


_N_MEMBERS = 100
_N_NON_MEMBERS = 100
_N_SAMPLES = _N_MEMBERS + _N_NON_MEMBERS


def _build_dataset() -> MIADataset:
    adult = fetch_openml(data_id=1590, as_frame=True, parser="auto")
    df = adult.frame  # type: ignore[union-attr]

    # Encode target to 0/1
    le = LabelEncoder()
    y_all = le.fit_transform(df[adult.target_names[0]])  # type: ignore[index]

    # Separate categorical and numeric columns
    X_all = df.drop(columns=adult.target_names)  # type: ignore[arg-type]
    cat_cols = X_all.select_dtypes(include=["category", "object"]).columns.tolist()
    num_cols = X_all.select_dtypes(include=["number"]).columns.tolist()

    # Build a preprocessing pipeline that turns everything into numeric arrays
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", "passthrough", num_cols),
            ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), cat_cols),
        ]
    )
    X_processed = preprocessor.fit_transform(X_all).astype(np.float32)

    # Subsample deterministically
    rng = np.random.RandomState(42)
    indices = rng.permutation(len(X_processed))[:_N_SAMPLES]
    X = X_processed[indices]
    y = y_all[indices]

    membership = [True] * _N_MEMBERS + [False] * (_N_SAMPLES - _N_MEMBERS)
    return build_mia_dataset_from_x_y_membership(X, y, membership)


SKLEARN_OPENML_ADULT = build_sklearn_use_case(
    dataset_name="openml-adult",
    model_name="GradientBoostingClassifier",
    model_blueprint=GradientBoostingClassifier(n_estimators=100, max_depth=5, random_state=0),
    wrapper_class=ScikitClassifierWrapper,
    dataset_factory=_build_dataset,
)
