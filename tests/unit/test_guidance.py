# SPDX-FileCopyrightText: 2026 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Essential offline checks for the questionnaire and its catalogue."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from docs.source._ext.guidance_catalogue import load_catalogue


CATALOGUE = load_catalogue()
ROOT = Path(__file__).resolve().parents[2]


def recommendations(task, facts, backend):
    node = shutil.which("node")
    if node is None:
        pytest.skip("JavaScript recommendation tests require Node.js")
    script = """
const fs = require("node:fs");
const engine = require(process.argv[1]);
const {catalogue, profile} = JSON.parse(fs.readFileSync(0, "utf8"));
process.stdout.write(JSON.stringify(engine.evaluate(catalogue, profile)));
"""
    result = subprocess.run(
        [node, "-e", script, str(ROOT / "docs/source/_static/guidance.js")],
        input=json.dumps(
            {
                "catalogue": CATALOGUE,
                "profile": {
                    "task": task,
                    "backend": backend,
                    "families": ["mia", "reconstruction", "discoverable_extraction"],
                    "facts": facts,
                },
            }
        ),
        text=True,
        capture_output=True,
        check=True,
        timeout=10,
    )
    return {result["name"]: result for result in json.loads(result.stdout)}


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


def test_task_and_wrapper_restrict_recommendations():
    facts = dict.fromkeys(CATALOGUE["facts"], True)
    results = recommendations("causal_lm", facts, "api")
    assert results["Perplexity"]["status"] == "compatible"
    assert results["LLMFromSamplingReconstruction"]["status"] == "incompatible"
    assert results["LiRA"]["status"] == "incompatible"
    assert recommendations("causal_lm", facts, "other")["Loss"]["status"] == "needs_information"


def test_catalogue_links_exist():
    paths = [CATALOGUE["customNotebook"]]
    paths += [attack["source"] for attack in CATALOGUE["attacks"].values()]
    paths += [example["path"] for example in CATALOGUE["examples"]]
    paths += ["src/paname/signal_extraction/model_wrappers/" + wrapper["file"] for wrapper in CATALOGUE["wrappers"]]
    for path in paths:
        assert (ROOT / path).is_file(), path
