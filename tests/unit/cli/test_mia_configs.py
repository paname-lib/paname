# SPDX-FileCopyrightText: 2026 PANAME Consortium (ANSSI, CNIL, Inria and PEReN)
#
# SPDX-License-Identifier: MIT

"""Unit tests for the CLI-tunable parameters of the registered MIAs."""

# Test scaffolding intentionally reuses fixture names and curried factories.
# pylint: disable=redefined-outer-name, unnecessary-lambda, protected-access

import inspect
from dataclasses import asdict
from typing import Any, cast
from unittest.mock import Mock

import numpy as np
import pytest
import tyro

from paname.cli import mia
from paname.extraction_techniques.mia import neighborhood, noise_label_only
from paname.extraction_techniques.mia.lira import LiRA
from paname.extraction_techniques.mia.min_k_prob import MinKProbMIA
from paname.extraction_techniques.mia.neighborhood import NeighborhoodMIA
from paname.extraction_techniques.mia.noise_label_only import NoiseLabelOnlyMIA
from paname.extraction_techniques.mia.rmia import RMIA
from paname.signal_extraction.model_wrappers.base import ModelWrapperBase


def _config(cls: type) -> Any:
    """Return the dynamically derived ``Config`` dataclass of an extraction class."""
    return cast(Any, cls)._get_config()


class _FakeUseCase:
    """Minimal stand-in for a :class:`PanameUseCase` driving the ``mia run`` wiring.

    The model wrapper and shadow pool are dummy objects: only the constructed
    MIA instances (and their *parameters*) are under test, and
    ``run_mia_audit`` / ``generate_mia_report`` are stubbed in the fixture.
    """

    def __init__(self, with_shadow: bool = False):
        self.model_wrapper_factory = lambda: object()
        self.dataloader_builder = None
        self.target_model_name = "fake"
        self.calibration_dataset_factory = (lambda: object()) if with_shadow else None
        self.shadow_model_pool_factory = (lambda _dataset, _path, run_seed=None: object()) if with_shadow else None
        self.reference_model_wrapper_factory = None
        self.seed = None


@pytest.fixture
def run_mia_audit_capture(monkeypatch):
    """Point the ``mia run`` command at stubs and capture the instantiated MIAs."""
    fake_use_case = _FakeUseCase(with_shadow=True)
    monkeypatch.setitem(mia.FILTERED_PANAME_USE_CASE_REGISTRY, "GPT2_IMDB", fake_use_case)
    monkeypatch.setattr(neighborhood, "TextNeighborPerturbator", lambda seed=None: Mock(seed=seed))

    captured = {}

    def _fake_audit(**kwargs):
        captured["mia_list"] = list(kwargs["mia_list"])
        return {}

    monkeypatch.setattr(mia, "run_mia_audit", _fake_audit)
    monkeypatch.setattr(mia, "generate_mia_report", lambda **_: None)
    return captured


def test_cli_help_exposes_config_flags(capsys):
    with pytest.raises(SystemExit):
        tyro.cli(mia.run, args=["--help"])
    help_text = capsys.readouterr().out
    assert "--configs.min-k-prob.k" in help_text
    assert "--configs.rmia.z-sample-fraction" in help_text
    assert "--configs.noise-label-only.num-perturb" in help_text


def test_config_groups_cover_tunable_mias():
    # Every tunable group maps to a registered MIA signature.
    assert set(mia.MIA_CONFIG_GROUPS) <= set(mia.MIA_REGISTRY)
    assert set(mia.MIA_CONFIG_GROUPS) == {
        "Min-k-prob",
        "RMIA",
        "LiRA",
        "Neighborhood",
        "NoiseLabelOnly",
        "direct-attack-model",
        "shadow-attack-model",
    }


def test_asdict_produces_per_attack_groups():
    groups = asdict(mia.MIAConfigs())
    assert groups["min_k_prob"] == {"k": 10}
    assert groups["rmia"]["z_sample_fraction"] == 1.0
    assert groups["rmia"]["random_state"] is None
    assert groups["noise_label_only"] == {"num_perturb": 25, "seed": None}
    assert groups["direct_attack_model"] == {"seed": None}
    assert groups["shadow_attack_model"] == {"seed": None}


def test_min_k_prob_k_is_overrideable(run_mia_audit_capture):
    configs = mia.MIAConfigs(min_k_prob=_config(MinKProbMIA)(k=5))
    mia.run(use_case_name="GPT2_IMDB", mias=["Min-k-prob"], configs=configs)

    (constructed_mia,) = run_mia_audit_capture["mia_list"]
    assert isinstance(constructed_mia, MinKProbMIA)
    assert constructed_mia.k == 5


def test_min_k_prob_keeps_registry_default(run_mia_audit_capture):
    mia.run(use_case_name="GPT2_IMDB", mias=["Min-k-prob"])
    (constructed_mia,) = run_mia_audit_capture["mia_list"]
    assert constructed_mia.k == 10


@pytest.mark.parametrize("mia_name", ["Reference-based", "MLM-likelihood-ratio"])
def test_reference_based_mias_load_reference_model(run_mia_audit_capture, mia_name):
    use_case = mia.FILTERED_PANAME_USE_CASE_REGISTRY["GPT2_IMDB"]
    reference_wrapper = object()
    reference_factory = Mock(return_value=reference_wrapper)
    use_case.reference_model_wrapper_factory = reference_factory

    mia.run(use_case_name="GPT2_IMDB", mias=[mia_name])

    (attack,) = run_mia_audit_capture["mia_list"]
    assert attack._reference_model_wrapper is reference_wrapper
    reference_factory.assert_called_once_with()


def test_mlm_likelihood_ratio_requires_reference_model(run_mia_audit_capture):
    with pytest.raises(ValueError, match="does not define a reference model"):
        mia.run(use_case_name="GPT2_IMDB", mias=["MLM-likelihood-ratio"])
    assert run_mia_audit_capture == {}


def test_rmia_z_sample_fraction_is_overrideable(run_mia_audit_capture):
    configs = mia.MIAConfigs(rmia=_config(RMIA)(z_sample_fraction=0.5, online=True))
    mia.run(use_case_name="GPT2_IMDB", mias=["RMIA"], configs=configs)

    (constructed_mia,) = run_mia_audit_capture["mia_list"]
    assert isinstance(constructed_mia, RMIA)
    assert constructed_mia.z_sample_fraction == 0.5
    assert constructed_mia.online is True


def test_noise_label_only_n_queries_and_default_perturbator(run_mia_audit_capture):
    configs = mia.MIAConfigs(noise_label_only=_config(NoiseLabelOnlyMIA)(num_perturb=40))
    mia.run(use_case_name="GPT2_IMDB", mias=["NoiseLabelOnly"], configs=configs)

    (constructed_mia,) = run_mia_audit_capture["mia_list"]
    assert constructed_mia.num_perturb == 40
    # A default perturbation estimator is provided so the CLI path does not crash.
    assert isinstance(constructed_mia.perturbator, noise_label_only.SklearnGaussianNoisePerturbator)


def test_configs_only_affect_selected_mias(run_mia_audit_capture):
    # Overriding RMIA must not change the parameters of an unrelated MIA in the same run.
    configs = mia.MIAConfigs(rmia=_config(RMIA)(z_sample_fraction=0.25))
    mia.run(use_case_name="GPT2_IMDB", mias=["RMIA", "Min-k-prob"], configs=configs)

    rmia_mia, min_k_mia = run_mia_audit_capture["mia_list"]
    assert rmia_mia.z_sample_fraction == 0.25
    assert min_k_mia.k == 10


@pytest.mark.parametrize("mia_name", sorted(mia.STOCHASTIC_MIAS))
@pytest.mark.parametrize("seed", [None, 0, 1234])
def test_default_configs_preserve_run_seed(run_mia_audit_capture, mia_name, seed):
    mia.run(use_case_name="GPT2_IMDB", mias=[mia_name], seed=seed)
    (attack,) = run_mia_audit_capture["mia_list"]
    assert attack.seed == (0 if seed is None else seed)


@pytest.mark.parametrize("mia_name", sorted(mia.STOCHASTIC_MIAS))
@pytest.mark.parametrize("seed", [0, 1234])
def test_per_attack_seed_overrides_run_seed(run_mia_audit_capture, mia_name, seed):
    attack_class, _ = mia.MIA_REGISTRY[mia_name]
    group = mia.MIA_CONFIG_GROUPS[mia_name]
    configs = mia.MIAConfigs(**{group: _config(attack_class)(seed=seed)})
    mia.run(use_case_name="GPT2_IMDB", mias=[mia_name], configs=configs, seed=73)
    (attack,) = run_mia_audit_capture["mia_list"]
    assert attack.seed == seed


def test_rmia_legacy_config_seed_overrides_run_seed(run_mia_audit_capture):
    configs = mia.MIAConfigs(rmia=_config(RMIA)(random_state=0))
    with pytest.warns(DeprecationWarning, match="random_state"):
        mia.run(use_case_name="GPT2_IMDB", mias=["RMIA"], configs=configs, seed=73)
    (attack,) = run_mia_audit_capture["mia_list"]
    assert attack.seed == 0


@pytest.mark.parametrize(
    ("mias", "configs", "attr", "expected"),
    [
        (["LiRA"], mia.MIAConfigs(li_ra=_config(LiRA)(online=True)), "online", True),
        (
            ["Neighborhood"],
            mia.MIAConfigs(neighborhood=_config(NeighborhoodMIA)(neighbors_batch_size=7)),
            "_neighbors_batch_size",
            7,
        ),
    ],
)
def test_other_tunable_mias_are_overrideable(run_mia_audit_capture, mias, configs, attr, expected):
    mia.run(use_case_name="GPT2_IMDB", mias=mias, configs=configs)
    (constructed_mia,) = run_mia_audit_capture["mia_list"]
    assert getattr(constructed_mia, attr) == expected


def test_config_group_keys_match_constructor_params():
    # Overriding relies on dataclass field names exactly matching the MIA
    # constructor parameters, so a rename on either side must not go unnoticed.
    for mia_name, group in mia.MIA_CONFIG_GROUPS.items():
        mia_class, _ = mia.MIA_REGISTRY[cast(mia.MIAName, mia_name)]
        init_params = set(inspect.signature(mia_class.__init__).parameters) - {"self"}
        config_keys = set(asdict(mia.MIAConfigs())[group])
        assert config_keys <= init_params, f"{mia_name} config keys {config_keys} not all accepted by {mia_class}"


def test_cli_flags_marshal_into_constructed_mia(run_mia_audit_capture):
    # Round-trips real kebab-case CLI flags through tyro into the constructed MIAs.
    # No model/extraction code runs: the audit is stubbed and MIA constructors are side-effect-free.
    tyro.cli(
        mia.run,
        args=[
            "--use-case-name",
            "GPT2_IMDB",
            "--mias",
            "RMIA",
            "Min-k-prob",
            "--configs.rmia.z-sample-fraction",
            "0.5",
            "--configs.rmia.online",
            "--configs.min-k-prob.k",
            "7",
        ],
    )

    rmia_mia, min_k_mia = run_mia_audit_capture["mia_list"]
    assert rmia_mia.z_sample_fraction == 0.5
    assert rmia_mia.online is True
    assert min_k_mia.k == 7


class _StaticLabelWrapper(ModelWrapperBase):
    """Fake :class:`TrueAndPredictedLabelModelWrapper` returning fixed labels.

    Predictions always match the ground truth, giving a robustness score of 1.0,
    while the perturbator still genuinely processes the ``SklearnBatch`` input.
    """

    def get_true_labels(self, batch):
        return batch[1]

    def get_predicted_labels(self, batch):
        return batch[1]


def test_noise_label_only_default_perturbator_is_usable():
    # The default perturbation estimator must not merely exist; it must genuinely
    # process a ``SklearnBatch`` (building the predicted-label signal arrays) and
    # feed the public ``*_from_signals`` scoring without crashing.
    batch = (np.arange(8, dtype=np.float32).reshape(4, 2), np.array([0, 1, 0, 1]))

    attack = NoiseLabelOnlyMIA(_StaticLabelWrapper(), num_perturb=3)  # no perturbator -> default branch
    assert isinstance(attack.perturbator, noise_label_only.SklearnGaussianNoisePerturbator)

    wrapper = _StaticLabelWrapper()
    true_labels = wrapper.get_true_labels(batch)
    # Predictions match ground truth under every perturbation => robustness 1.0.
    perturbated_pred_labels = tuple(
        wrapper.get_predicted_labels(perturbation)
        for perturbation in attack.perturbator.perturbate(batch, attack.num_perturb).perturbations
    )

    scores = NoiseLabelOnlyMIA.compute_mia_score_from_signals(true_labels, perturbated_pred_labels)
    assert scores.shape == (4,)
    assert np.allclose(scores, 1.0)
