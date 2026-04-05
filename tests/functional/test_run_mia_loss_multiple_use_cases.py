# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT


from typing import Any, Literal

import numpy as np
import pytest
from ppaname.use_case.cifar10_classifier import CIFAR10_CLASSIFIER
from sklearn.exceptions import NotFittedError

from paname.extraction_techniques.mia.abstract_onoff_shadow_mia import AbstractONOFFShadowMIA
from paname.extraction_techniques.mia.abstract_shadow_mia import AbstractShadowMIA
from paname.extraction_techniques.mia.base import AbstractMIA, BatchT
from paname.extraction_techniques.mia.lira import LiRA
from paname.extraction_techniques.mia.loss import LossMIA
from paname.extraction_techniques.mia.rmia import RMIA
from paname.extraction_techniques.mia.shokri2017 import ShadowAttackModelMIA
from paname.metrics.mia import MIAResult
from paname.mia_runner import run_mia_audit
from paname.signal_extraction.extractors import LossExtractor
from paname.use_cases.bert_imdb import BERT_IMDB
from paname.use_cases.sklearn_classifier_synthetic import SKLEARN_CLASSIFIER_SYNTHETIC


MIAName = Literal[
    # Simple score based attacks
    "Loss",
    # Simple score based attacks (LLM only)
    "Perplexity",
    "Z-lib",
    "Min-k-prob",
    # Attack Model (w Shadow Models)
    "shadow-attack-model",
    # Likelihood test (w Shadow Models)
    "LiRA",
    "RMIA",
]

MiaRegistry = dict[MIAName, tuple[type[AbstractMIA[BatchT]], dict[str, Any]]]
CLASSIFIER_MIA_REGISTRY: MiaRegistry = {
    "Loss": (LossMIA, {}),
}


@pytest.fixture
def sklearn_classifier_synthetic():
    return SKLEARN_CLASSIFIER_SYNTHETIC


@pytest.fixture
def bert_imdb():
    return BERT_IMDB


@pytest.fixture
def cifar10_classifier():
    return CIFAR10_CLASSIFIER


@pytest.mark.parametrize(
    "use_case",
    [
        ("sklearn_classifier_synthetic"),
        ("bert_imdb"),
        ("cifar10_classifier"),
    ],
)
def test_run_mia_classifier_nontransductive(use_case, tmp_path):

    MIA_NAME = "Loss"

    tmp_path = tmp_path / "fit_then_compute_mia_scores"
    tmp_path.mkdir(parents=True, exist_ok=True)

    # Model
    wrapped_model = use_case.model_wrapper_factory()
    shadow_model_pool = None
    if use_case.shadow_model_pool_factory and use_case.calibration_dataset_factory:
        calibration_dataset = use_case.calibration_dataset_factory()
        shadow_model_pool = use_case.shadow_model_pool_factory(calibration_dataset, tmp_path)
    audit_dataset = use_case.audit_dataset_factory()

    # MIA
    mia_class, mia_kwargs = CLASSIFIER_MIA_REGISTRY[MIA_NAME]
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
    tpr1 = mia_result.metrics["TPR@1%"]
    # tpr001 = mia_result.metrics["TPR@0.01%"]

    assert 0.6 < auc < 0.75
    assert 0.01 <= tpr1
    # assert 0.0001 <= tpr001
