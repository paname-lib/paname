# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense


import numpy as np
import pytest
from paname_core.extraction_techniques.mia.abstract_shadow_mia import AbstractShadowMIA
from paname_core.mia_runner import run_mia_audit

from tests.functional.conftest import build_mia_registry
from paname.use_cases.sklearn_regressor_synthetic import SKLEARN_REGRESSOR_SYNTHETIC


@pytest.fixture(name="regressor_use_case")
def regressor_use_cas_fixture():
    return SKLEARN_REGRESSOR_SYNTHETIC


@pytest.mark.parametrize(
    "mia_name, auc_expected",
    [
        ("Loss", 0.69),
    ],
)
def test_run_mia_regressor_nontransductive(mia_name, auc_expected, regressor_use_case, tmp_path):

    tmp_path = tmp_path / "fit_then_compute_mia_scores"
    tmp_path.mkdir(parents=True, exist_ok=True)

    wrapped_model = regressor_use_case.model_wrapper_factory()
    audit_dataset = regressor_use_case.audit_dataset_factory()
    shadow_model_pool = None
    if regressor_use_case.shadow_model_pool_factory and regressor_use_case.calibration_dataset_factory:
        calibration_dataset = regressor_use_case.calibration_dataset_factory()
        shadow_model_pool = regressor_use_case.shadow_model_pool_factory(
            calibration_dataset, tmp_path / regressor_use_case.name
        )

    mia_class, mia_kwargs = build_mia_registry()[mia_name]
    run_mia_kwargs = mia_kwargs.copy()
    if issubclass(mia_class, AbstractShadowMIA):
        run_mia_kwargs["shadow_model_pool"] = shadow_model_pool

    mia = mia_class(wrapped_model, **run_mia_kwargs)
    mia_results_dict = run_mia_audit(regressor_use_case, [mia], tmp_path)

    mia_result = list(mia_results_dict.values())[0]
    mia_scores = mia_result.results["mia_scores"]

    assert len(mia_scores) == len(audit_dataset)
    assert np.all(np.isfinite(mia_scores))

    auc = mia_result.metrics["AUC"]
    # tpr1 = mia_result.metrics["TPR@1%"]

    assert auc == pytest.approx(auc_expected, abs=0.05)
