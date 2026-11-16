# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense


import numpy as np
import pytest

from paname.extraction_techniques.mia.base import AbstractShadowMIA
from paname.mia_runner import run_mia_audit
from tests.functional.conftest import build_mia_registry
from paname_use_cases.bert_wnut import BERT_WNUT17
from paname_use_cases.cifar10_mobilenet import ONNX_IMAGE_CLASSIFIER_CIFAR10, TORCH_IMAGE_CLASSIFIER_CIFAR10
from paname_use_cases.sklearn_classifier_synthetic import SKLEARN_CLASSIFIER_SYNTHETIC
from paname_use_cases.sklearn_regressor_synthetic import SKLEARN_REGRESSOR_SYNTHETIC


def _run_mia_multiple_use_case(use_case, auc_expected, tmp_path):

    MIA_NAME = "Loss"

    tmp_path = tmp_path / "fit_then_compute_mia_scores"
    tmp_path.mkdir(parents=True, exist_ok=True)

    # Model
    wrapped_model = use_case.model_wrapper_factory()
    shadow_model_pool = None
    if use_case.shadow_model_pool_factory and use_case.calibration_dataset_factory:
        calibration_dataset = use_case.calibration_dataset_factory()
        shadow_model_pool = use_case.shadow_model_pool_factory(calibration_dataset, tmp_path / use_case.name)
    audit_dataset = use_case.audit_dataset_factory()

    # MIA
    mia_class, mia_kwargs = build_mia_registry(MIA_NAME)
    run_mia_kwargs = mia_kwargs.copy()
    # Append ShadowModelPool if mia needs it
    if issubclass(mia_class, AbstractShadowMIA):
        run_mia_kwargs["shadow_model_pool"] = shadow_model_pool

    mia = mia_class(wrapped_model, **run_mia_kwargs)

    # Run Audit for one specific MIA
    mia_results_dict = run_mia_audit(use_case, [mia], tmp_path)

    ## Assertions on MIA results
    mia_result = list(mia_results_dict.values())[0]

    # MIA score shape
    mia_scores = mia_result.results["mia_scores"]

    assert len(mia_scores) == len(audit_dataset)
    assert np.all(np.isfinite(mia_scores))

    # Check metrics
    auc = mia_result.metrics["AUC"]
    assert auc_expected == pytest.approx(auc, abs=0.05)


@pytest.mark.parametrize(
    "use_case, auc_expected",
    [
        (SKLEARN_CLASSIFIER_SYNTHETIC, 0.79),
        (SKLEARN_REGRESSOR_SYNTHETIC, 0.69),
        pytest.param(
            TORCH_IMAGE_CLASSIFIER_CIFAR10,
            0.52,
            marks=[pytest.mark.huggingface],
        ),
        pytest.param(
            ONNX_IMAGE_CLASSIFIER_CIFAR10,
            0.43,
            marks=[
                pytest.mark.huggingface,
                pytest.mark.skipif(
                    ONNX_IMAGE_CLASSIFIER_CIFAR10 is None,
                    reason="requires the `onnx-cpu` or `onnx-gpu` extra",
                ),
            ],
        ),
    ],
    ids=[
        # LLMs
        # "huggingface_bert_imdb",
        # "huggingface_gpt2_wikitext",
        # Sklearn
        "sklearn_synthetic",
        "sklearn_regressor_synthetic",
        # Vision
        "torch_cifar10",
        "onnx_cifar10",
    ],
)
def test_run_mia_multiple_use_case(use_case, auc_expected, tmp_path):
    _run_mia_multiple_use_case(use_case, auc_expected, tmp_path)


@pytest.mark.huggingface
@pytest.mark.parametrize(
    "use_case, auc_expected",
    [
        (BERT_WNUT17, 0.71),
    ],
    ids=[
        "bert_wnut17",
    ],
)
def test_run_mia_multiple_use_case_ner(use_case, auc_expected, tmp_path):
    _run_mia_multiple_use_case(use_case, auc_expected, tmp_path)
