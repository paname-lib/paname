# SPDX-FileCopyrightText: 2026 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Model-free guidance and questionnaire behaviour."""

from pathlib import Path

import pytest

from paname.guidance import ModelProfile, ProfileInput, suggest_attacks, suggest_use_cases
from paname.guidance.notebook import GuidanceWizard
from paname.guidance.taxonomy import ATTACK_CATALOG, FACTS, TASKS, USE_CASE_CATALOG


def recommendations(task, facts, families=("mia", "reconstruction")):
    return {result.name: result for result in suggest_attacks(ModelProfile(task, families=families, facts=facts))}


@pytest.mark.parametrize("value,expected", [(True, "compatible"), (False, "incompatible"), (None, "needs_information")])
def test_token_scores_remain_distinct_from_generation(value, expected):
    results = recommendations("causal_lm", {"logprobs": value, "text_generation": True, "sampling": True})
    assert results["Perplexity"].status == expected
    assert results["LLMReconstruction"].status == expected


def test_reconstruction_generation_and_scoring_requirements():
    results = recommendations("causal_lm", {"logprobs": True})
    assert results["Perplexity"].status == "compatible"
    assert results["LLMReconstruction"].status == "needs_information"
    assert set(results["LLMReconstruction"].unknown) == {"text_generation", "sampling"}
    results = recommendations("diffusion", {"image_generation": True}, ("reconstruction",))
    assert results["DiffusionReconstruction"].status == "compatible"
    assert all(result.family == "reconstruction" for result in results.values())


def test_learned_attack_accepts_any_available_feature():
    facts: dict[str, bool | None] = dict.fromkeys(("loss", "logits", "embeddings", "gradients"), False)
    facts["calibration"] = True
    assert recommendations("causal_lm", facts)["direct-attack-model"].status == "incompatible"
    facts["loss"] = None
    assert recommendations("causal_lm", facts)["direct-attack-model"].status == "needs_information"
    facts["loss"] = True
    assert recommendations("causal_lm", facts)["direct-attack-model"].status == "compatible"


def test_task_restrictions_and_explanations():
    results = recommendations("tabular_regression", {"loss": True, "logits": True})
    assert results["Loss"].status == "compatible"
    assert results["LiRA"].status == "incompatible"
    assert results["LiRA"].missing
    assert results["Reference-based"].unknown == ("reference",)


@pytest.mark.parametrize("value,expected", [(True, "compatible"), (False, "incompatible"), (None, "needs_information")])
def test_rmia_requires_a_comparison_population(value, expected):
    facts = dict.fromkeys(("logits", "true_labels", "shadow_pool", "shadow_data"), True)
    facts["population_data"] = value
    results = recommendations("image_classification", facts, ("mia",))
    assert results["RMIA"].status == expected
    assert results["LiRA"].status == "compatible"


def test_training_capability_does_not_supply_prepared_shadow_models():
    facts = {"shadow_training": True, "population_data": True, "loss": True, "shadow_data": True}
    result = recommendations("causal_lm", facts, ("mia",))["shadow-attack-model"]
    assert result.status == "needs_information"
    assert result.unknown == ("shadow_pool",)
    facts["shadow_pool"] = False
    assert recommendations("causal_lm", facts, ("mia",))["shadow-attack-model"].status == "incompatible"


def test_prepared_shadow_models_do_not_require_training_capability():
    facts = {"shadow_pool": True, "shadow_data": True, "loss": True, "shadow_training": False}
    assert recommendations("causal_lm", facts, ("mia",))["shadow-attack-model"].status == "compatible"


@pytest.mark.parametrize("backend", ["huggingface", "gguf", "vllm", "api"])
def test_examples_prioritize_backend(backend):
    assert suggest_use_cases(ModelProfile("causal_lm", backend=backend))[0].backend == backend


def test_reconstruction_examples_match_the_reconstruction_workflow():
    examples = suggest_use_cases(ModelProfile("causal_lm", backend="huggingface", families=("reconstruction",)))
    assert examples[0].path == "examples/others/reconstruction_carlini2020.py"
    assert all("discoverable_extraction" not in example.path for example in examples)
    assert all("mias_clm" not in example.path for example in examples)


@pytest.mark.parametrize(
    "task",
    [
        "text_classification",
        "token_classification",
        "image_classification",
        "tabular_classification",
        "tabular_regression",
    ],
)
def test_unsupported_reconstruction_tasks_do_not_recommend_mia_examples(task):
    assert not suggest_use_cases(ModelProfile(task, families=("reconstruction",)))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"task": "unknown"},
        {"task": "causal_lm", "backend": "unknown"},
        {"task": "causal_lm", "families": ()},
        {"task": "causal_lm", "facts": {"typo": True}},
        {"task": "causal_lm", "facts": {"loss": "yes"}},
    ],
)
def test_profile_rejects_invalid_values(kwargs):
    with pytest.raises(ValueError):
        ModelProfile(**kwargs)


@pytest.mark.parametrize("task", TASKS)
@pytest.mark.parametrize("families", [("mia",), ("reconstruction",), ("mia", "reconstruction")])
@pytest.mark.parametrize("answer", [True, False, None])
def test_widget_journeys_update_the_supplied_dictionary(task, families, answer):
    model: ProfileInput = {"task": None, "backend": None, "facts": {}}
    wizard = GuidanceWizard(model)
    assert wizard.next.disabled
    wizard.choice.value = families
    wizard.next.click()
    wizard.choice.value = task
    wizard.next.click()
    wizard.choice.value = "other"
    wizard.next.click()
    for _ in range(len(FACTS) + 1):
        if wizard.profile is not None:
            break
        wizard.choice.value = answer
        wizard.next.click()
    assert wizard.profile is not None
    assert model["task"] == task
    assert model.get("families") == families
    assert model["facts"] == wizard.profile.facts
    assert all(result.family in families for result in wizard.results)
    wizard.back.click()
    assert wizard.profile is None and not wizard.results
    wizard.next.click()
    assert wizard.profile is not None
    wizard.restart.click()
    assert wizard.profile is None and wizard.step == 0
    assert model["task"] is None and model["facts"] == {}


def test_changing_task_clears_stale_capabilities():
    model: ProfileInput = {"task": "causal_lm", "families": ("mia", "reconstruction"), "facts": {"logprobs": True}}
    wizard = GuidanceWizard(model)
    wizard.next.click()
    wizard.choice.value = "diffusion"
    assert model["task"] == "diffusion"
    assert model["facts"] == {}
    assert "logprobs" not in wizard.question_keys()
    assert "image_generation" in wizard.question_keys()


def test_catalogue_links_and_prerequisites():
    root = Path(__file__).resolve().parents[2]
    for attack in ATTACK_CATALOG.values():
        assert (root / attack.source).is_file()
        assert set(attack.tasks) <= TASKS.keys()
        assert set(attack.requires) <= FACTS.keys()
        assert all(set(group) <= FACTS.keys() for group in attack.any_of)
    assert all((root / example.path).is_file() for example in USE_CASE_CATALOG)
