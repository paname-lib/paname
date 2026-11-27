# SPDX-FileCopyrightText: 2026 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Model-free catalogue and recommendation behaviour."""

import ast
import copy
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from docs.source._ext.guidance_catalogue import load_catalogue


CATALOGUE = load_catalogue()
ROOT = Path(__file__).resolve().parents[2]


def run_engine(method, profile, catalogue=None):
    node = shutil.which("node")
    if node is None:
        pytest.skip("JavaScript recommendation tests require Node.js")
    script = """
const fs = require("node:fs");
const engine = require(process.argv[1]);
const {catalogue, profile, method} = JSON.parse(fs.readFileSync(0, "utf8"));
process.stdout.write(JSON.stringify(engine[method](catalogue, profile)));
"""
    result = subprocess.run(
        [node, "-e", script, str(ROOT / "docs/source/_static/guidance.js")],
        input=json.dumps({"catalogue": catalogue or CATALOGUE, "profile": profile, "method": method}),
        text=True,
        capture_output=True,
        check=True,
        timeout=10,
    )
    return json.loads(result.stdout)


def recommendations(task, facts, families=("mia", "reconstruction", "discoverable_extraction"), backend=None):
    if backend is None:
        backend = {
            "causal_lm": "huggingface",
            "token_classification": "huggingface",
            "masked_lm": "huggingface",
            "image_classification": "torch",
            "text_classification": "torch",
            "tabular_classification": "sklearn",
            "tabular_regression": "sklearn",
            "diffusion": "diffusers",
        }[task]
    results = run_engine("evaluate", {"task": task, "backend": backend, "families": families, "facts": facts})
    return {result["name"]: result for result in results}


@pytest.mark.parametrize("value,expected", [(True, "compatible"), (False, "incompatible"), (None, "needs_information")])
def test_token_scores_remain_distinct_from_generation(value, expected):
    results = recommendations("causal_lm", {"logprobs": value, "text_generation": True, "sampling": True})
    assert results["Perplexity"]["status"] == expected
    assert results["LLMFromSamplingReconstruction"]["status"] == expected


def test_reconstruction_generation_and_scoring_requirements():
    results = recommendations("causal_lm", {"logprobs": True})
    assert results["Perplexity"]["status"] == "compatible"
    assert results["LLMFromSamplingReconstruction"]["status"] == "needs_information"
    assert set(key for group in results["LLMFromSamplingReconstruction"]["unknown"] for key in group) == {
        "text_generation",
        "sampling",
    }
    results = recommendations("diffusion", {"image_generation": True}, ("reconstruction",))
    assert results["DiffusionCliqueReconstruction"]["status"] == "compatible"
    assert all(result["family"] == "reconstruction" for result in results.values())


def test_learned_attack_accepts_any_available_feature():
    facts: dict[str, bool | None] = dict.fromkeys(("loss", "logits", "embeddings", "gradients"), False)
    facts["calibration"] = True
    assert recommendations("causal_lm", facts)["direct-attack-model"]["status"] == "incompatible"
    facts["loss"] = None
    assert recommendations("causal_lm", facts)["direct-attack-model"]["status"] == "needs_information"
    facts["loss"] = True
    assert recommendations("causal_lm", facts)["direct-attack-model"]["status"] == "compatible"


def test_task_restrictions_and_explanations():
    results = recommendations("tabular_regression", {"loss": True, "logits": True})
    assert results["Loss"]["status"] == "compatible"
    assert results["LiRA"]["status"] == "incompatible"
    assert results["LiRA"]["missing"]
    assert results["Reference-based"]["unknown"] == [["reference"]]


@pytest.mark.parametrize("value,expected", [(True, "compatible"), (False, "incompatible"), (None, "needs_information")])
def test_rmia_requires_a_comparison_population(value, expected):
    facts: dict[str, bool | None] = dict.fromkeys(("logits", "true_labels", "shadow_pool", "shadow_data"), True)
    facts["population_data"] = value
    results = recommendations("image_classification", facts, ("mia",))
    assert results["RMIA"]["status"] == expected
    assert results["LiRA"]["status"] == "compatible"


def test_training_capability_is_an_alternative_to_prepared_shadow_models():
    facts = {"shadow_training": True, "population_data": True, "loss": True, "shadow_data": True}
    result = recommendations("causal_lm", facts, ("mia",))["shadow-attack-model"]
    assert result["status"] == "compatible"
    facts["shadow_pool"] = False
    assert recommendations("causal_lm", facts, ("mia",))["shadow-attack-model"]["status"] == "compatible"
    facts["shadow_training"] = False
    assert recommendations("causal_lm", facts, ("mia",))["shadow-attack-model"]["status"] == "incompatible"


def test_prepared_shadow_models_do_not_require_training_capability():
    facts = {"shadow_pool": True, "shadow_data": True, "loss": True, "shadow_training": False}
    assert recommendations("causal_lm", facts, ("mia",))["shadow-attack-model"]["status"] == "compatible"


def test_question_groups_follow_catalogue():
    groups = run_engine("questionKeys", "causal_lm")
    assert "shadow_training" in groups["resources"]
    assert "population_data" in groups["resources"]
    assert "logprobs" in groups["signals"]
    assert "image_generation" not in groups["signals"]


def test_catalogue_links_and_prerequisites():
    for attack in CATALOGUE["attacks"].values():
        assert (ROOT / attack["source"]).is_file()
    for example in CATALOGUE["examples"]:
        assert (ROOT / example["path"]).is_file()
    for wrapper in CATALOGUE["wrappers"]:
        source = ROOT / "src/paname/signal_extraction/model_wrappers" / wrapper["file"]
        assert source.is_file()
        assert f"class {wrapper['name']}(" in source.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    "old,new",
    [
        ('requires = ["loss"]', 'requires = ["typo"]'),
        ('tasks = ["causal_lm"]', 'tasks = ["unknown_task"]'),
        ('backend = "huggingface"', 'backend = "unknown_backend"'),
        ("any_of = []", "any_of = [[]]"),
        ('group = "signals"', 'group = "unknown_group"'),
        ('signals = ["image_generation"]', 'signals = ["unknown_signal"]'),
        ('signals = ["image_generation"]', 'signals = ["image_pool"]'),
        ('wrapperMethods = ["get_loss"]', "wrapperMethods = []"),
    ],
)
def test_catalogue_rejects_invalid_references(tmp_path, old, new):
    path = tmp_path / "taxonomy.toml"
    source = (ROOT / "docs/guidance/taxonomy.toml").read_text(encoding="utf-8")
    assert old in source
    path.write_text(source.replace(old, new, 1), encoding="utf-8")
    with pytest.raises(ValueError):
        load_catalogue(path)


def test_new_entries_are_used_without_engine_changes():
    catalogue = copy.deepcopy(CATALOGUE)
    catalogue["facts"]["new_signal"] = {
        "wrapperMethods": ["get_new_signal"],
        "label": "New signal?",
        "help": "A new wrapper output",
        "group": "signals",
        "related": [],
    }
    catalogue["wrappers"][0]["signals"].append("new_signal")
    catalogue["attacks"]["NewAttack"] = {
        "family": "mia",
        "tasks": ["causal_lm"],
        "requires": ["new_signal"],
        "any_of": [],
    }
    profile = {"task": "causal_lm", "backend": "huggingface", "families": ["mia"], "facts": {"new_signal": True}}
    results = run_engine("evaluate", profile, catalogue)
    assert next(result for result in results if result["name"] == "NewAttack")["status"] == "compatible"
    assert "new_signal" in run_engine("questionKeys", "causal_lm", catalogue)["signals"]


LEARNED_AND_LOSS = {"Loss", "Reference-based", "direct-attack-model", "shadow-attack-model"}
CAUSAL_ATTACKS = LEARNED_AND_LOSS | {
    "LiRA",
    "RMIA",
    "Perplexity",
    "Min-k-prob",
    "Z-lib",
    "Neighborhood",
    "LLMFromSamplingReconstruction",
    "DiscoverableExtraction",
}
CLASSIFIER_ATTACKS = LEARNED_AND_LOSS | {"NoiseLabelOnly", "MultiTargetHSJA", "LiRA", "RMIA"}


@pytest.mark.parametrize(
    "backend,task,expected",
    [
        ("huggingface", "causal_lm", CAUSAL_ATTACKS),
        ("huggingface", "token_classification", LEARNED_AND_LOSS | {"LiRA", "RMIA"}),
        ("huggingface", "masked_lm", LEARNED_AND_LOSS),
        ("torch", "image_classification", CLASSIFIER_ATTACKS),
        ("torch", "tabular_classification", CLASSIFIER_ATTACKS),
        ("torch", "text_classification", CLASSIFIER_ATTACKS - {"NoiseLabelOnly", "MultiTargetHSJA"}),
        ("onnx", "image_classification", LEARNED_AND_LOSS | {"LiRA", "RMIA"}),
        ("onnx", "text_classification", LEARNED_AND_LOSS | {"LiRA", "RMIA"}),
        ("onnx", "tabular_classification", LEARNED_AND_LOSS | {"LiRA", "RMIA"}),
        ("sklearn", "tabular_classification", CLASSIFIER_ATTACKS),
        ("sklearn", "tabular_regression", LEARNED_AND_LOSS),
        ("gguf", "causal_lm", CAUSAL_ATTACKS),
        ("vllm", "causal_lm", CAUSAL_ATTACKS),
<<<<<<< Updated upstream
        ("api", "causal_lm", CAUSAL_ATTACKS - {"LLMFromSamplingReconstruction"}),
        ("diffusers", "diffusion", {"DiffusionCliqueMIA", "DiffusionCliqueReconstruction"}),
=======
        ("api", "causal_lm", CAUSAL_ATTACKS - {"LLMReconstruction"}),
        ("diffusers", "diffusion", {"DiffusionReconstruction"}),
>>>>>>> Stashed changes
    ],
)
def test_wrapper_attack_compatibility_matrix(backend, task, expected):
    # Even an optimistic answer cannot grant a method the wrapper does not implement.
    facts = dict.fromkeys(CATALOGUE["facts"], True)
    results = recommendations(task, facts, backend=backend)
    assert {name for name, result in results.items() if result["status"] == "compatible"} == expected


def test_onnx_likelihood_attacks_can_use_loss_without_label_methods():
    facts = dict.fromkeys(CATALOGUE["facts"], True)
    results = recommendations("image_classification", facts, backend="onnx")
    assert results["Loss"]["status"] == "compatible"
    assert results["LiRA"]["status"] == "compatible"
    assert results["RMIA"]["status"] == "compatible"
    facts["loss"] = False
    logits_only = recommendations("image_classification", facts, backend="onnx")
    assert logits_only["LiRA"]["status"] == "incompatible"
    assert logits_only["RMIA"]["status"] == "incompatible"
    assert results["NoiseLabelOnly"]["wrapperMissing"] == [["predicted_labels"], ["true_labels"]]


def test_learned_attack_intersects_feature_choices_with_wrapper_support():
    facts = dict.fromkeys(CATALOGUE["facts"], True)
    facts["loss"] = False
    results = recommendations("causal_lm", facts, backend="api")
    assert results["direct-attack-model"]["status"] == "incompatible"
    # The same answers work with the HF wrapper's gradients or fixed-size features.
    assert recommendations("causal_lm", facts)["direct-attack-model"]["status"] == "compatible"


@pytest.mark.parametrize("value,expected", [(True, "compatible"), (False, "incompatible"), (None, "needs_information")])
def test_wrapper_support_does_not_override_data_or_signal_answers(value, expected):
    result = recommendations("causal_lm", {"loss": value}, backend="gguf")["Loss"]
    assert result["status"] == expected


@pytest.mark.parametrize("backend", ["other", "torch", None])
def test_missing_wrapper_needs_verification_even_with_all_yes_answers(backend):
    facts = dict.fromkeys(CATALOGUE["facts"], True)
    profile = {"task": "causal_lm", "backend": backend, "families": ["mia"], "facts": facts}
    result = next(result for result in run_engine("evaluate", profile) if result["name"] == "Loss")
    assert result["status"] == "needs_information"
    assert ["wrapper"] in result["unknown"]


def test_precomputed_diffusion_pool_is_not_a_standalone_attack():
    results = recommendations("diffusion", {"image_pool": True}, backend="other")
    assert "DiffusionCliqueMIA" not in results
    assert "image_pool" not in run_engine("questionKeys", "diffusion")["resources"]


def test_discoverable_extraction_requires_topk_and_known_pairs_not_generation():
    facts: dict[str, bool | None] = {
        "logprobs": True,
        "topk_logprobs": False,
        "prefix_suffix": True,
        "text_generation": False,
    }
    results = recommendations("causal_lm", facts, backend="api")
    assert results["Perplexity"]["status"] == "compatible"
    assert results["DiscoverableExtraction"]["status"] == "incompatible"
    facts["topk_logprobs"] = True
    assert recommendations("causal_lm", facts, backend="api")["DiscoverableExtraction"]["status"] == "compatible"
    facts["prefix_suffix"] = None
    assert recommendations("causal_lm", facts, backend="api")["DiscoverableExtraction"]["status"] == "needs_information"


def test_catalogue_capabilities_match_concrete_public_wrapper_methods():
    # Resolve concrete implementations without importing optional GPU runtimes.
    # Protocol stubs in base.py must never count as implemented methods.
    directory = ROOT / "src/paname/signal_extraction/model_wrappers"
    classes = {
        node.name: node
        for path in directory.glob("*.py")
        if path.name != "base.py"
        for node in ast.parse(path.read_text(encoding="utf-8")).body
        if isinstance(node, ast.ClassDef)
    }

    def implemented_methods(name):
        definition = classes[name]
        methods = {node.name for node in definition.body if isinstance(node, ast.FunctionDef)}
        for base in definition.bases:
            parent = base.value if isinstance(base, ast.Subscript) else base
            if isinstance(parent, ast.Name) and parent.id in classes:
                methods.update(implemented_methods(parent.id))
        return methods

    for wrapper in CATALOGUE["wrappers"]:
        methods = implemented_methods(wrapper["name"])
        expected = {
            key
            for key, fact in CATALOGUE["facts"].items()
            if fact.get("wrapperMethods") and set(fact["wrapperMethods"]) <= methods
        }
        assert set(wrapper["signals"]) == expected, wrapper["name"]
