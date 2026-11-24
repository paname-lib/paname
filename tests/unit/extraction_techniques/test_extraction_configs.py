# SPDX-FileCopyrightText: 2026 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Unit tests for the automatic ``Config`` derivation across extraction families."""

# Test scaffolding intentionally reuses a local _config helper.
# pylint: disable=unnecessary-lambda, protected-access

from typing import Any, cast

import pytest

from paname.extraction_techniques.configurable import Configurable, build_config_container
from paname.extraction_techniques.mia.base import AbstractMIA, SignalBasedAbstractMIA
from paname.extraction_techniques.mia.noise_label_only import NoiseLabelOnlyMIA
from paname.extraction_techniques.reconstruction.base import AbstractReconstruction
from paname.extraction_techniques.reconstruction.diffusion_clique import DiffusionCliqueReconstruction
from paname.extraction_techniques.reconstruction.llm_from_sampling import LLMFromSamplingReconstruction


def _config(cls: type) -> Any:
    """Return the dynamically derived ``Config`` dataclass of an extraction class."""
    return cast(Any, cls)._get_config()


def test_base_classes_derive_no_config():
    # The abstract bases only inject their model wrapper, so they expose no Config.
    assert AbstractMIA._get_config() is None
    assert SignalBasedAbstractMIA._get_config() is None
    assert AbstractReconstruction._get_config() is None


def test_llm_from_sampling_reconstruction_config_is_derived_from_constructor():
    fields = {name for name in _config(LLMFromSamplingReconstruction).__dataclass_fields__}
    assert fields == {
        "num_samples",
        "max_new_tokens",
        "initial_temp",
        "final_temp",
        "top_k",
        "generation_batch_size",
        "seed",
    }
    # The injected MIA evaluator is an object-typed dependency, not a tunable.
    assert "mia_evaluator" not in fields
    assert "model_wrapper" not in fields
    assert _config(LLMFromSamplingReconstruction)(num_samples=7).num_samples == 7
    assert _config(LLMFromSamplingReconstruction)().final_temp == 1.0


def test_diffusion_clique_reconstruction_config_is_derived_from_constructor():
    fields = {name for name in _config(DiffusionCliqueReconstruction).__dataclass_fields__}
    assert {
        "num_samples",
        "num_inference_steps",
        "guidance_scale",
        "generation_batch_size",
    } <= fields
    # Object-typed dependencies (MIA evaluator class/instance, kwargs dict) are excluded.
    assert not {"mia_evaluator", "mia_kwargs", "model_wrapper"} & fields
    assert _config(DiffusionCliqueReconstruction)(guidance_scale=3.5).guidance_scale == 3.5


@pytest.mark.parametrize(
    "cls",
    [
        NoiseLabelOnlyMIA,
        LLMFromSamplingReconstruction,
        DiffusionCliqueReconstruction,
    ],
)
def test_object_dependencies_are_never_tunable(cls):
    # Object-typed constructor parameters (perturbators, evaluators) must not leak
    # into the derived Config, whatever their default.
    object_params = {
        "perturbation_estimator",
        "mia_evaluator",
        "mia_kwargs",
        "custom_neighbor_generator",
        "attack_model_blueprint",
    }
    fields = {name for name in _config(cls).__dataclass_fields__}
    assert not object_params & fields


def test_manual_config_override_wins():
    # A subclass that overrides _get_config must have its hand-written dataclass
    # returned, in preference to the auto-derived one.
    from dataclasses import dataclass, fields

    class Custom(Configurable):
        def __init__(self, model_wrapper, alpha: int = 3, beta: float = 0.5):  # pylint: disable=unused-argument
            super().__init__()

    class WithManualConfig(Custom):
        @classmethod
        def _get_config(cls) -> type | None:
            @dataclass
            class Config:
                """Hand-written, custom control."""

                alpha: int = 99

            return Config

    assert [f.name for f in fields(cast(type, WithManualConfig._get_config()))] == ["alpha"]
    assert cast(type, WithManualConfig._get_config()).alpha == 99
    # The auto-derived path still works for the plain subclass.
    assert {f.name for f in fields(cast(type, Custom._get_config()))} == {"alpha", "beta"}


def test_dynamic_default_uses_none_sentinel():
    # A dynamic default (computed from a sibling arg) is expressed in the Config as
    # a None sentinel that the constructor resolves. DiffusionCliqueMIA.patch_size
    # is the canonical example.
    from paname.extraction_techniques.reconstruction.diffusion_clique import DiffusionCliqueMIA

    fields = set(_config(DiffusionCliqueMIA).__dataclass_fields__)
    # ``device`` is not a derived field: it is typed ``str | torch.device``
    # (a union mixing scalar and non-scalar), so it is excluded as non-scalar.
    assert fields == {"patch_size", "early_exiting_threshold", "parallel", "filter_black_images"}
    assert _config(DiffusionCliqueMIA)().patch_size is None


def test_reconstruction_configs_bundle_technique_configs():
    # The reconstruction CLI exposes one container whose fields mirror the
    # registered techniques' derived Configs (--configs.<group>.*).
    from dataclasses import asdict

    from paname.scripts import reconstruction

    assert set(asdict(reconstruction.ReconstructionConfigs())) == {
        "llm_from_sampling_reconstruction",
        "diffusion_clique_reconstruction",
    }
    llm = asdict(reconstruction.ReconstructionConfigs())["llm_from_sampling_reconstruction"]
    # LLMFromSamplingReconstruction's tunable constructor parameters, available over the CLI.
    assert {"num_samples", "max_new_tokens", "initial_temp", "generation_batch_size"} <= set(llm)
    assert llm["initial_temp"] == 2.0
    diffusion = asdict(reconstruction.ReconstructionConfigs())["diffusion_clique_reconstruction"]
    assert {"num_samples", "guidance_scale", "num_inference_steps"} <= set(diffusion)


def test_build_config_container_slugs_names_and_filters_non_tunable():
    # The shared builder turns a registry into (name->group, Configs), slugging
    # the group names and dropping objects without a tunable config.
    from dataclasses import asdict

    class Tunable(Configurable):
        def __init__(self, model_wrapper, alpha: int = 3):  # pylint: disable=unused-argument
            super().__init__()

    class NonTunable(Configurable):
        def __init__(self, model_wrapper):  # pylint: disable=unused-argument
            super().__init__()

    group_names, container = build_config_container(
        {"SomeName": (Tunable, {}), "NoOpts": (NonTunable, {})}, "FakeConfigs"
    )
    assert group_names == {"SomeName": "some_name"}
    assert asdict(container()) == {"some_name": {"alpha": 3}}

    # A registry whose objects all derive no config yields an empty container.
    _, empty = build_config_container({"NoOpts": (NonTunable, {})}, "FakeConfigs")
    assert asdict(empty()) == {}
