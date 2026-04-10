# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

import numpy as np
import pytest
import torch
from sklearn.exceptions import NotFittedError

from paname.extraction_techniques.mia.abstract_onoff_shadow_mia import AbstractONOFFShadowMIA
from paname.extraction_techniques.mia.abstract_shadow_mia import AbstractShadowMIA
from paname.extraction_techniques.mia.noise_label_only import NoiseLabelOnlyMIA
from paname.extraction_techniques.mia.shokri2017 import ShadowAttackModelMIA
from paname.metrics.mia import MIAResult
from paname.mia_runner import run_mia_audit
from paname.perturbator.gaussian_perturbation_estimator import (
    SklearnGaussianNoisePerturbator,
)
from paname.signal_extraction.extractors import LossExtractor
from paname.use_cases.sklearn_classifier_synthetic import SKLEARN_CLASSIFIER_SYNTHETIC
from tests.functional.conftest import build_mia_registry


_DEFAULT_STD_RATIO = 0.1
_RANDOM_STATE = 42


@pytest.fixture
def classifier_use_case():
    return SKLEARN_CLASSIFIER_SYNTHETIC


@pytest.mark.parametrize(
    "mia_name",
    [
        ("Loss"),
        ("NoiseLabelOnlyMIA"),
        ("direct-attack-model"),
        ("shadow-attack-model"),
        ("LiRA"),
        ("RMIA"),
    ],
)
def test_run_mia_classifier_nontransductive(mia_name, classifier_use_case, tmp_path):

    # NOTE: for Noise-label-only to be deterministic
    np.random.seed(_RANDOM_STATE)
    torch.manual_seed(_RANDOM_STATE)

    tmp_path = tmp_path / "fit_then_compute_mia_scores"
    tmp_path.mkdir(parents=True, exist_ok=True)

    # Model
    wrapped_model = classifier_use_case.model_wrapper_factory()
    audit_dataset = classifier_use_case.audit_dataset_factory()
    calibration_dataset = classifier_use_case.calibration_dataset_factory()

    # Handle specific MIA args NOTE: manually for now

    # ShadowModelPool initialization if relevant (calibration data dependant)
    shadow_model_pool = None
    if classifier_use_case.shadow_model_pool_factory and classifier_use_case.calibration_dataset_factory:
        calibration_dataset = classifier_use_case.calibration_dataset_factory()
        shadow_model_pool = classifier_use_case.shadow_model_pool_factory(
            calibration_dataset, tmp_path / classifier_use_case.name
        )
    # Gaussian Data Perturbator initialization if relevant (calibration and/or audit data dependant)
    # NOTE: could be in fit_mia method also with a relevant heuristic
    perturbation_std = np.mean(np.array(audit_dataset["x"]).std(axis=0)) * _DEFAULT_STD_RATIO
    perturbation_estimator = SklearnGaussianNoisePerturbator(std=perturbation_std)

    # MIA
    mia_class, mia_kwargs = build_mia_registry()[mia_name]
    run_mia_kwargs = mia_kwargs.copy()

    # Append ShadowModelPool if mia needs it
    if issubclass(mia_class, AbstractShadowMIA):
        run_mia_kwargs["shadow_model_pool"] = shadow_model_pool
    # Append Perturbator if mia needs it
    if issubclass(mia_class, NoiseLabelOnlyMIA):
        run_mia_kwargs["perturbation_estimator"] = perturbation_estimator

    mia = mia_class(wrapped_model, **run_mia_kwargs)

    # Run Audit for one specific MIA
    mia_results_dict = run_mia_audit(classifier_use_case, [mia], tmp_path)

    ## Assertions on MIA results
    mia_result = list(mia_results_dict.values())[0]

    # MIA score shape
    mia_scores = np.array(mia_result.results["mia_scores"])

    assert len(mia_scores) == len(audit_dataset)
    assert np.all(np.isfinite(mia_scores))

    # Check metrics
    auc = mia_result.metrics["AUC"]
    # tpr1 = mia_result.metrics["TPR@1%"]
    # tpr001 = mia_result.metrics["TPR@0.01%"]

    assert 0.6 < auc < 1.0
    # assert 0.01 <= tpr1
    # assert 0.0001 <= tpr001

    # Scores from probability-based MIAs should be bounded
    if mia_name in ("shadow-attack-model",):
        assert np.all((mia_scores >= 0) & (mia_scores <= 1)), "Scores should be probabilities in [0, 1]"


@pytest.mark.parametrize(
    "mia_name",
    [
        ("LiRA"),
        ("RMIA"),
    ],
)
def test_run_mia_classifier_transductive(mia_name, classifier_use_case, tmp_path):
    # Transductive: shadow models are trained on the audit dataset (online=True).

    tmp_path = tmp_path / "transductive_case"
    tmp_path.mkdir(parents=True, exist_ok=True)

    # Model
    wrapped_model = classifier_use_case.model_wrapper_factory()
    audit_dataset = classifier_use_case.audit_dataset_factory()

    # Transductive: train shadow models on audit data
    shadow_model_pool = classifier_use_case.shadow_model_pool_factory(
        audit_dataset, tmp_path / classifier_use_case.name
    )

    # MIA
    mia_class, mia_kwargs = build_mia_registry()[mia_name]
    assert issubclass(mia_class, AbstractONOFFShadowMIA)
    run_mia_kwargs = mia_kwargs.copy()
    run_mia_kwargs["shadow_model_pool"] = shadow_model_pool
    run_mia_kwargs["online"] = True

    mia = mia_class(wrapped_model, **run_mia_kwargs)
    dataloader_builder = classifier_use_case.dataloader_builder
    membership_audit = np.array(audit_dataset["membership"])

    mia_scores = mia.fit_compute_mia_score(mia_dataset=audit_dataset, dataloader_builder=dataloader_builder)

    mia_result = MIAResult(membership_audit, mia_scores)

    # MIA score shape
    mia_scores = mia_result.results["mia_scores"]

    assert len(mia_scores) == len(audit_dataset)
    assert np.all(np.isfinite(mia_scores))

    # Check metrics
    auc = mia_result.metrics["AUC"]
    # tpr1 = mia_result.metrics["TPR@1%"]
    # tpr001 = mia_result.metrics["TPR@0.01%"]

    assert 0.65 < auc < 1.0
    # assert 0.01 <= tpr1
    # assert 0.0001 <= tpr001


def test_compute_mia_score_without_fit_raises(classifier_use_case, tmp_path):

    audit_dataset = classifier_use_case.audit_dataset_factory()
    model_wrapper = classifier_use_case.model_wrapper_factory()
    calibration_dataset = classifier_use_case.calibration_dataset_factory()
    shadow_pool = classifier_use_case.shadow_model_pool_factory(
        calibration_dataset, tmp_path / classifier_use_case.name
    )
    dataloader_builder = classifier_use_case.dataloader_builder

    # Initialize MIA
    loss_signal = LossExtractor()
    mia = ShadowAttackModelMIA(
        model_wrapper=model_wrapper,
        shadow_model_pool=shadow_pool,
        signal_extractor=loss_signal,
    )

    # Try to run MIA without fitting first, should raise NotFittedError
    with pytest.raises(NotFittedError, match="must be fitted"):
        # Score (without fit first, should fail)
        mia.compute_mia_score(audit_dataset, dataloader_builder)
