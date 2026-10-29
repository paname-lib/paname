# SPDX-FileCopyrightText: 2026 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Model-free catalogue and recommendation behaviour."""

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


def recommendations(task, facts, families=("mia", "reconstruction")):
    results = run_engine("evaluate", {"task": task, "families": families, "facts": facts})
    return {result["name"]: result for result in results}


@pytest.mark.parametrize("value,expected", [(True, "compatible"), (False, "incompatible"), (None, "needs_information")])
def test_token_scores_remain_distinct_from_generation(value, expected):
    results = recommendations("causal_lm", {"logprobs": value, "text_generation": True, "sampling": True})
    assert results["Perplexity"]["status"] == expected
    assert results["LLMReconstruction"]["status"] == expected


def test_reconstruction_generation_and_scoring_requirements():
    results = recommendations("causal_lm", {"logprobs": True})
    assert results["Perplexity"]["status"] == "compatible"
    assert results["LLMReconstruction"]["status"] == "needs_information"
    assert set(key for group in results["LLMReconstruction"]["unknown"] for key in group) == {
        "text_generation",
        "sampling",
    }
    results = recommendations("diffusion", {"image_generation": True}, ("reconstruction",))
    assert results["DiffusionReconstruction"]["status"] == "compatible"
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


def test_training_capability_does_not_supply_prepared_shadow_models():
    facts = {"shadow_training": True, "population_data": True, "loss": True, "shadow_data": True}
    result = recommendations("causal_lm", facts, ("mia",))["shadow-attack-model"]
    assert result["status"] == "needs_information"
    assert result["unknown"] == [["shadow_pool"]]
    facts["shadow_pool"] = False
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
        "label": "New signal?",
        "help": "A new wrapper output",
        "group": "signals",
        "related": [],
    }
    catalogue["attacks"]["NewAttack"] = {
        "family": "mia",
        "tasks": ["causal_lm"],
        "requires": ["new_signal"],
        "any_of": [],
    }
    profile = {"task": "causal_lm", "families": ["mia"], "facts": {"new_signal": True}}
    results = run_engine("evaluate", profile, catalogue)
    assert next(result for result in results if result["name"] == "NewAttack")["status"] == "compatible"
    assert "new_signal" in run_engine("questionKeys", "causal_lm", catalogue)["signals"]
