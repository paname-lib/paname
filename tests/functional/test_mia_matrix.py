# SPDX-FileCopyrightText: 2026 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""End-to-end Cartesian coverage of concrete wrappers and existing MIAs."""

import ast
from pathlib import Path

import numpy as np
import pytest
from sklearn.ensemble import RandomForestClassifier

from paname.extraction_techniques.mia.shadow_models.attacks.base import AbstractLikelihoodRatioMIA, AbstractShadowMIA
from paname.metrics.mia import MIAResult
from paname.mia_runner import run_mia_audit
from paname.perturbators.gaussian import ScikitGaussianNoisePerturbator, TorchGaussianNoisePerturbator
from paname.perturbators.text_neighbors import TextNeighborPerturbator
from paname.signal_extraction.extractors import LossExtractor
from paname.use_case import PanameUseCase
from tests.functional.mia_matrix import ATTACKS, REQUIRED_METHODS, WRAPPERS, WrapperCase, matrix_parameters
from tests.functional.mia_use_cases import build_use_case


WRAPPER_CLASSES = {
    "sklearn-classifier": "ScikitClassifierWrapper",
    "sklearn-regressor": "ScikitRegressorWrapper",
    "torch-classifier": "TorchClassifierWrapper",
    "onnx-classifier": "ONNXWrapper",
    "hf-causal": "HuggingfaceCausalLMWrapper",
    "hf-masked": "HuggingfaceMaskedLMWrapper",
    "hf-token-classification": "HuggingfaceTokenClassificationWrapper",
    "gguf": "GGUFModelWrapper",
    "vllm": "VllmModelWrapper",
    "api": "OpenAICompatibleLLMWrapper",
    "diffusion": "DiffusersTextToImageWrapper",
}


@pytest.fixture(name="functional_use_case", scope="module")
def fixture_functional_use_case(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory):
    spec: WrapperCase = request.param
    directory = tmp_path_factory.mktemp(spec.name)
    use_case = build_use_case(spec, directory, run_all=bool(request.config.getoption("--run-all")))
    return spec, use_case, directory


def _attack(name: str, spec: WrapperCase, use_case: PanameUseCase, directory: Path, *, online: bool = False):
    attack_class, defaults = ATTACKS[name]
    kwargs = defaults.copy()
    wrapper = use_case.model_wrapper_factory()
    assert type(wrapper).__name__ == WRAPPER_CLASSES[spec.name]
    assert all(callable(getattr(wrapper, method, None)) for method in REQUIRED_METHODS[name])
    if issubclass(attack_class, AbstractShadowMIA):
        assert use_case.shadow_model_pool_factory is not None
        assert use_case.calibration_dataset_factory is not None
        population = use_case.audit_dataset_factory() if online else use_case.calibration_dataset_factory()
        kwargs["shadow_model_pool"] = use_case.shadow_model_pool_factory(population, directory / "shadows")
    if name in {"LiRA", "RMIA"}:
        kwargs["online"] = online
    if name in {"direct-attack-model", "shadow-attack-model"}:
        kwargs.update(
            signal_extractor=LossExtractor(),
            attack_model_blueprint=RandomForestClassifier(n_estimators=8, random_state=42),
        )
    if name == "Reference-based":
        assert use_case.reference_model_wrapper_factory is not None
        kwargs["reference_model_wrapper"] = use_case.reference_model_wrapper_factory()
    if name == "NoiseLabelOnly":
        std = float(np.asarray(use_case.audit_dataset_factory()["x"]).std(axis=0).mean()) * 0.1
        perturbator = (
            TorchGaussianNoisePerturbator if spec.name == "torch-classifier" else ScikitGaussianNoisePerturbator
        )
        kwargs.update(perturbator=perturbator(std=std, seed=42), num_perturb=3)
    if name == "Neighborhood":
        kwargs.update(
            custom_neighbor_perturbator=TextNeighborPerturbator(
                seed=42,
                model_name="google/bert_uncased_L-2_H-128_A-2",
                max_tokens_to_mask=2,
            ),
            num_neighbor=2,
            neighbors_batch_size=3,
        )
    if name == "HopSkipJump":
        n_classes = len(np.unique(use_case.audit_dataset_factory()["y"]))
        kwargs.update(
            n_classes=n_classes, n_iter=1, initial_num_evals=2, max_num_evals=2, n_binary_search_steps=2, device="cpu"
        )
    return attack_class(wrapper, **kwargs)


def _assert_result(result: MIAResult, use_case: PanameUseCase, name: str):
    dataset = use_case.audit_dataset_factory()
    scores = np.asarray(result.results["mia_scores"])
    assert scores.shape == (len(dataset),)
    assert np.issubdtype(scores.dtype, np.number)
    assert np.all(np.isfinite(scores))
    np.testing.assert_array_equal(result.results["membership"], dataset.membership)
    assert 0.0 <= result.metrics["AUC"] <= 1.0
    assert all(np.isfinite(metric) for metric in result.metrics.values())
    if name in {"direct-attack-model", "shadow-attack-model", "NoiseLabelOnly", "RMIA"}:
        assert np.all((scores >= 0) & (scores <= 1))


@pytest.mark.parametrize(
    "attack_name, functional_use_case", matrix_parameters(), indirect=["functional_use_case"], scope="module"
)
def test_attack_wrapper_audit(attack_name, functional_use_case, tmp_path):
    spec, use_case, directory = functional_use_case
    attack = _attack(attack_name, spec, use_case, directory)

    results = run_mia_audit(use_case, [attack], tmp_path)

    assert list(results) == [type(attack).__name__]
    _assert_result(results[type(attack).__name__], use_case, attack_name)
    if attack.requires_fitting:
        assert attack.is_fitted


@pytest.mark.parametrize(
    "attack_name, functional_use_case",
    matrix_parameters(transductive=True),
    indirect=["functional_use_case"],
    scope="module",
)
def test_likelihood_wrapper_transductive(attack_name, functional_use_case):
    spec, use_case, directory = functional_use_case
    attack = _attack(attack_name, spec, use_case, directory, online=True)
    assert isinstance(attack, AbstractLikelihoodRatioMIA)
    dataset = use_case.audit_dataset_factory()

    scores = attack.fit_compute_mia_score(dataset, use_case.dataloader_builder)

    _assert_result(MIAResult(dataset.membership, scores), use_case, attack_name)
    assert attack.is_fitted


def test_matrix_requires_explicit_coverage_for_every_attack_and_wrapper():
    assert set(ATTACKS) == set(REQUIRED_METHODS)
    assert {case.name for case in WRAPPERS} == set(WRAPPER_CLASSES)
    directory = Path(__file__).resolve().parents[2] / "src/paname/signal_extraction/model_wrappers"
    concrete_wrappers = {
        node.name
        for path in directory.glob("*.py")
        if path.name != "base.py"
        for node in ast.parse(path.read_text()).body
        if isinstance(node, ast.ClassDef) and node.name.endswith("Wrapper") and not node.name.startswith("Abstract")
    }
    assert concrete_wrappers == set(WRAPPER_CLASSES.values())
    assert len(matrix_parameters()) == len(WRAPPERS) * len(ATTACKS)
