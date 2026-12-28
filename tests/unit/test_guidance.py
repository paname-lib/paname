# SPDX-FileCopyrightText: 2026 PANAME Consortium (ANSSI, CNIL, Inria and PEReN)
#
# SPDX-License-Identifier: MIT

"""Essential offline checks for the questionnaire and its catalogue."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from docs.source._ext.guidance_catalogue import load_catalogue, load_catalogue_fr


CATALOGUE = load_catalogue()
# Structural parity with the English catalogue is enforced at import time.
CATALOGUE_FR = load_catalogue_fr()
ROOT = Path(__file__).resolve().parents[2]


def run_engine(method, *args, catalogue=CATALOGUE):
    node = shutil.which("node")
    if node is None:
        pytest.skip("JavaScript recommendation tests require Node.js")
    script = """
const fs = require("node:fs");
const engine = require(process.argv[1]);
const {method, args} = JSON.parse(fs.readFileSync(0, "utf8"));
process.stdout.write(JSON.stringify(engine[method](...args)));
"""
    result = subprocess.run(
        [node, "-e", script, str(ROOT / "docs/source/_static/guidance.js")],
        input=json.dumps({"method": method, "args": [catalogue, *args]}),
        text=True,
        capture_output=True,
        check=True,
        timeout=10,
    )
    return json.loads(result.stdout)


def recommendations(task, facts, backend):
    results = run_engine(
        "evaluate",
        {
            "task": task,
            "backend": backend,
            "families": ["mia", "reconstruction", "discoverable_extraction"],
            "facts": facts,
        },
    )
    return {result["name"]: result for result in results}


@pytest.mark.parametrize("value,expected", [(True, "compatible"), (False, "incompatible"), (None, "needs_information")])
def test_answers_preserve_three_states(value, expected):
    results = recommendations(
        "causal_lm", {"logprobs": value, "text_generation": True, "sampling": True}, "huggingface"
    )
    assert results["Perplexity"]["status"] == expected
    assert results["LLMFromSamplingReconstruction"]["status"] == expected


def test_mandatory_prerequisites_and_alternative_signals():
    facts = {"loss": True, "calibration": True}
    assert recommendations("causal_lm", facts, "huggingface")["direct-attack-model"]["status"] == "compatible"
    facts["calibration"] = False
    assert recommendations("causal_lm", facts, "huggingface")["direct-attack-model"]["status"] == "incompatible"
    facts["calibration"] = True
    facts.update(dict.fromkeys(("loss", "logits", "embeddings", "gradients"), False))
    assert recommendations("causal_lm", facts, "huggingface")["direct-attack-model"]["status"] == "incompatible"


def test_shadow_model_alternatives_and_conditional_labels():
    facts = {
        "shadow_models": True,
        "shadow_training": True,
        "shadow_pool": False,
        "shadow_data": True,
        "population_data": True,
        "logits": True,
        "loss": False,
        "logprobs": False,
        "embeddings": False,
        "gradients": False,
    }
    for attack in ("LiRA", "RMIA"):
        assert recommendations("image_classification", facts, "torch")[attack]["status"] == "needs_information"
    facts["true_labels"] = False
    for attack in ("LiRA", "RMIA"):
        assert recommendations("image_classification", facts, "torch")[attack]["status"] == "incompatible"
    facts["loss"] = True
    for attack in ("LiRA", "RMIA"):
        assert recommendations("image_classification", facts, "torch")[attack]["status"] == "compatible"
    facts["shadow_training"] = False
    for attack in ("LiRA", "RMIA"):
        assert recommendations("image_classification", facts, "torch")[attack]["status"] == "incompatible"


@pytest.mark.parametrize("task", CATALOGUE["tasks"])
def test_token_probabilities_question_is_only_asked_for_causal_language_models(task):
    questions = run_engine("questionKeys", task, {"shadow_models": True})
    assert ("logprobs" in questions["signals"]) == (task == "causal_lm")


@pytest.mark.parametrize("value", [True, False, None])
def test_shadow_questions_only_appear_after_yes(value):
    questions = run_engine("questionKeys", "image_classification", {"shadow_models": value})["resources"]
    assert "shadow_models" in questions
    for key in ("shadow_training", "shadow_pool", "shadow_data"):
        assert (key in questions) == (value is True)
    assert "population_data" in questions
    assert "shadow_models" not in run_engine("questionKeys", "diffusion")["resources"]


@pytest.mark.parametrize("backend", CATALOGUE["backends"])
def test_wrapper_choice_limits_tasks(backend):
    tasks = run_engine("taskKeys", backend)
    expected = (
        set(CATALOGUE["tasks"])
        if backend == "other"
        else {task for wrapper in CATALOGUE["wrappers"] if wrapper["backend"] == backend for task in wrapper["tasks"]}
    )
    assert set(tasks) == expected


@pytest.mark.parametrize("wrapper", CATALOGUE["wrappers"], ids=lambda wrapper: wrapper["name"])
def test_questions_only_ask_for_supported_wrapper_methods(wrapper):
    for task in wrapper["tasks"]:
        questions = run_engine("questionKeys", task, {"shadow_models": True}, wrapper["backend"])
        for key in questions["signals"] + questions["resources"]:
            if CATALOGUE["facts"][key].get("wrapperMethods"):
                assert key in wrapper["signals"]


def test_api_wrapper_skips_generation_but_keeps_scoring_and_extraction_questions():
    questions = run_engine("questionKeys", "causal_lm", {}, "api")
    assert set(questions["signals"]) == {"loss", "logprobs", "topk_logprobs"}
    assert {"reference", "neighbors", "prefix_suffix", "calibration"} <= set(questions["resources"])


def test_onnx_skips_resources_needed_only_by_unsupported_label_attacks():
    questions = run_engine("questionKeys", "image_classification", {"shadow_models": True}, "onnx")
    assert set(questions["signals"]) == {"loss", "logits"}
    assert {"true_labels", "numeric_perturbations", "class_seeds"}.isdisjoint(questions["resources"])
    assert {"calibration", "shadow_models", "shadow_data", "population_data"} <= set(questions["resources"])


def test_diffusers_asks_about_auxiliary_prompts_and_image_generation():
    assert run_engine("questionKeys", "diffusion", {}, "diffusers") == {
        "resources": ["reconstruction_text"],
        "signals": ["image_generation"],
    }


@pytest.mark.parametrize("backend", ["diffusers", "other"])
@pytest.mark.parametrize("value", [False, None])
def test_diffusion_reconstruction_is_absent_without_confirmed_auxiliary_prompts(backend, value):
    facts = {"image_generation": True, "reconstruction_text": value}
    assert "DiffusionCliqueReconstruction" not in recommendations("diffusion", facts, backend)
    assert "DiffusionCliqueReconstruction" not in recommendations("diffusion", {"image_generation": True}, backend)


def test_diffusion_reconstruction_requires_both_prompts_and_generation():
    facts = {"reconstruction_text": True, "image_generation": True}
    result = recommendations("diffusion", facts, "diffusers")["DiffusionCliqueReconstruction"]
    assert result["status"] == "compatible"
    assert {tuple(item["keys"]) for item in result["requirements"]} == {
        ("reconstruction_text",),
        ("image_generation",),
    }
    facts["image_generation"] = False
    assert recommendations("diffusion", facts, "diffusers")["DiffusionCliqueReconstruction"]["status"] == "incompatible"


@pytest.mark.parametrize("task", CATALOGUE["tasks"])
def test_reconstruction_text_is_asked_for_text_and_image_reconstruction(task):
    questions = run_engine("questionKeys", task)
    assert ("reconstruction_text" in questions["resources"]) == (task in {"causal_lm", "diffusion"})


@pytest.mark.parametrize("value", [True, False, None])
def test_auxiliary_text_is_optional_for_text_reconstruction(value):
    facts = {"text_generation": True, "sampling": True, "logprobs": True, "reconstruction_text": value}
    result = recommendations("causal_lm", facts, "vllm")["LLMFromSamplingReconstruction"]
    assert result["status"] == "compatible"


@pytest.mark.parametrize("task", CATALOGUE["tasks"])
def test_unknown_wrapper_keeps_questions_open(task):
    assert run_engine("questionKeys", task, {}, "other") == run_engine("questionKeys", task)


@pytest.mark.parametrize("value,expected", [(True, "compatible"), (False, "incompatible"), (None, "needs_information")])
def test_hidden_shadow_answers_do_not_validate_requirements(value, expected):
    facts = dict.fromkeys(CATALOGUE["facts"], True)
    facts["shadow_models"] = value
    results = recommendations("image_classification", facts, "torch")
    for attack in ("LiRA", "RMIA", "shadow-attack-model"):
        assert results[attack]["status"] == expected
    assert results["Loss"]["status"] == "compatible"


def test_task_and_wrapper_restrict_recommendations():
    facts = dict.fromkeys(CATALOGUE["facts"], True)
    results = recommendations("causal_lm", facts, "api")
    assert results["Perplexity"]["status"] == "compatible"
    assert results["LLMFromSamplingReconstruction"]["status"] == "incompatible"
    assert results["LiRA"]["status"] == "incompatible"
    assert recommendations("causal_lm", facts, "other")["Loss"]["status"] == "needs_information"


def test_recommendations_rank_compatibility_before_cost():
    results = list(recommendations("causal_lm", {"logprobs": True, "loss": False}, "huggingface").values())
    statuses = [result["status"] for result in results]
    assert set(statuses) == {"compatible", "needs_information", "incompatible"}
    assert statuses == sorted(statuses, key=["compatible", "needs_information", "incompatible"].index)
    assert results[0]["status"] == "compatible"


def test_vllm_starts_with_simple_signal_mias_even_when_all_requirements_are_met():
    results = list(recommendations("causal_lm", dict.fromkeys(CATALOGUE["facts"], True), "vllm").values())
    names = [result["name"] for result in results]
    assert set(names[:3]) <= {"Loss", "Perplexity", "Min-k-prob", "Z-lib", "Reference-based"}
    assert names[0] == "Loss"
    assert names.index("Perplexity") < names.index("Neighborhood") < names.index("direct-attack-model")
    assert names.index("direct-attack-model") < names.index("shadow-attack-model")


@pytest.mark.parametrize("task,backend", [("causal_lm", "vllm"), ("image_classification", "torch")])
def test_recommendations_order_computational_cost_within_approach(task, backend):
    results = recommendations(task, dict.fromkeys(CATALOGUE["facts"], True), backend).values()
    for approach in ("signal_mia", "learned_mia", "extraction"):
        costs = [
            result["cost"] for result in results if result["status"] == "compatible" and result["approach"] == approach
        ]
        assert costs == sorted(costs)


def test_compatible_learned_attack_precedes_unavailable_signal_mias():
    facts = dict.fromkeys(CATALOGUE["facts"], False)
    facts.update(logits=True, calibration=True)
    results = list(recommendations("image_classification", facts, "torch").values())
    assert results[0]["name"] == "direct-attack-model"
    assert results[0]["status"] == "compatible"


@pytest.mark.parametrize("value,expected", [(True, "validated"), (False, "not_validated"), (None, "to_check")])
def test_requirement_status_matches_answers(value, expected):
    result = recommendations("causal_lm", {"logprobs": value}, "huggingface")["Perplexity"]
    assert result["requirements"] == [{"keys": ["logprobs"], "status": expected}]


def test_requirements_include_wrapper_restrictions():
    facts = {"logprobs": True, "text_generation": True, "sampling": True}
    result = recommendations("causal_lm", facts, "api")["LLMFromSamplingReconstruction"]
    assert {item["status"] for item in result["requirements"]} == {"validated", "not_validated"}
    result = recommendations("causal_lm", {"logprobs": True}, "other")["Perplexity"]
    assert result["requirements"] == [
        {"keys": ["logprobs"], "status": "validated"},
        {"keys": ["wrapper"], "status": "to_check"},
    ]


def test_requirement_alternatives_include_conditional_labels():
    facts = dict.fromkeys(CATALOGUE["facts"], False)
    facts["logits"] = True
    for true_labels, expected in [(False, "not_validated"), (None, "to_check"), (True, "validated")]:
        facts["true_labels"] = true_labels
        result = recommendations("image_classification", facts, "torch")["LiRA"]
        signals = next(item for item in result["requirements"] if "logits" in item["keys"])
        assert signals["status"] == expected
    facts["true_labels"] = False
    facts["loss"] = True
    result = recommendations("image_classification", facts, "torch")["LiRA"]
    signals = next(item for item in result["requirements"] if "logits" in item["keys"])
    assert signals["status"] == "validated"


def test_gradient_mia_follows_last_layer_gradient_support():
    assert recommendations("image_classification", {"gradients": True}, "torch")["Gradient"]["status"] == "compatible"
    assert recommendations("image_classification", {"gradients": True}, "onnx")["Gradient"]["status"] == "incompatible"
    assert (
        recommendations("image_classification", {"gradients": None}, "torch")["Gradient"]["status"]
        == "needs_information"
    )


def test_reference_based_requires_scalar_signal_and_reference():
    facts = dict.fromkeys(CATALOGUE["facts"], False)
    facts.update(reference=True, loss=True)
    assert recommendations("image_classification", facts, "torch")["Reference-based"]["status"] == "compatible"
    facts.update(loss=False, logits=True, embeddings=True, gradients=True)
    assert recommendations("image_classification", facts, "torch")["Reference-based"]["status"] == "incompatible"
    facts.update(loss=True, reference=False)
    assert recommendations("image_classification", facts, "torch")["Reference-based"]["status"] == "incompatible"


@pytest.mark.parametrize("task", CATALOGUE["tasks"])
def test_masked_lm_energy_question_is_only_asked_for_masked_language_models(task):
    questions = run_engine("questionKeys", task, {"shadow_models": True})
    assert ("masked_lm_energy" in questions["signals"]) == (task == "masked_lm")


def test_mlm_likelihood_ratio_requires_masked_lm_energy_and_reference():
    facts = {"masked_lm_energy": True, "reference": True}
    assert recommendations("masked_lm", facts, "huggingface")["MLM-likelihood-ratio"]["status"] == "compatible"
    assert recommendations("causal_lm", facts, "huggingface")["MLM-likelihood-ratio"]["status"] == "incompatible"
    assert (
        recommendations("masked_lm", {"masked_lm_energy": None, "reference": True}, "huggingface")[
            "MLM-likelihood-ratio"
        ]["status"]
        == "needs_information"
    )
    assert (
        recommendations("masked_lm", {"masked_lm_energy": True, "reference": False}, "huggingface")[
            "MLM-likelihood-ratio"
        ]["status"]
        == "incompatible"
    )


def test_masked_lm_source_adapter_is_an_example_candidate():
    path = "src/paname/signal_extraction/model_wrappers/huggingface_lm.py"
    for catalogue in (CATALOGUE, CATALOGUE_FR):
        candidates = run_engine("exampleCandidates", "masked_lm", catalogue=catalogue)
        assert path in {example["path"] for example in candidates}


def test_catalogue_links_exist():
    paths = [CATALOGUE["customNotebook"]]
    paths += [attack["source"] for attack in CATALOGUE["attacks"].values()]
    paths += [example["path"] for example in CATALOGUE["examples"]]
    paths += ["src/paname/signal_extraction/model_wrappers/" + wrapper["file"] for wrapper in CATALOGUE["wrappers"]]
    for path in paths:
        assert (ROOT / path).is_file(), path


def test_fr_catalogue_reproduces_en_recommendations():
    profile = {
        "task": "causal_lm",
        "backend": "huggingface",
        "families": ["mia", "reconstruction", "discoverable_extraction"],
        "facts": {"logprobs": True, "text_generation": True, "sampling": True, "calibration": False},
    }
    en = run_engine("evaluate", profile)
    fr = run_engine("evaluate", profile, catalogue=CATALOGUE_FR)
    assert [result["name"] for result in fr] == [result["name"] for result in en]
    assert {result["name"]: result["status"] for result in fr} == {result["name"]: result["status"] for result in en}


def test_fr_catalogue_question_keys_match_en():
    en = run_engine("questionKeys", "image_classification", {"shadow_models": True}, "torch")
    fr = run_engine("questionKeys", "image_classification", {"shadow_models": True}, "torch", catalogue=CATALOGUE_FR)
    assert fr == en


def test_fr_catalogue_links_exist():
    paths = [CATALOGUE_FR["customNotebook"]]
    paths += [attack["source"] for attack in CATALOGUE_FR["attacks"].values()]
    paths += [example["path"] for example in CATALOGUE_FR["examples"]]
    paths += ["src/paname/signal_extraction/model_wrappers/" + wrapper["file"] for wrapper in CATALOGUE_FR["wrappers"]]
    for path in paths:
        assert (ROOT / path).is_file(), path
