# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Same-seed determinism of the stochastic MIAs on the sklearn use case.

For each stochastic MIA available on the sklearn classifier use case, the audit is run
twice with fresh MIA instances but the same explicit seed. The membership scores of both
runs must be bitwise identical.

This guards the seed propagation contract of each MIA:

- ``NoiseLabelOnlyMIA``: seed -> ``perturbator.reset_seed`` (fresh unseeded
  perturbator per run, only the MIA's seed can make both runs agree);
- ``DirectAttackModelMIA`` / ``AttackModelWithShadowModelsMIA``: seed -> attack model ``random_state``;
- ``RMIA``: seed -> internal ``np.random.default_rng`` (z subsampling, exercised here via
  ``z_sample_fraction < 1.0``);
- ``LiRA``: no seed parameter (deterministic given the shadow model pool).

``NeighborhoodMIA`` is LLM-only (TextBatch) and is therefore not covered here.
"""

import numpy as np
import pytest

from paname.extraction_techniques.mia.attack_model import DirectAttackModelMIA
from paname.extraction_techniques.mia.noise_label_only import NoiseLabelOnlyMIA
from paname.extraction_techniques.mia.shadow_models.attacks.attack_model import AttackModelWithShadowModelsMIA
from paname.extraction_techniques.mia.shadow_models.attacks.lira import LiRA
from paname.extraction_techniques.mia.shadow_models.attacks.rmia import RMIA
from paname.mia_runner import run_mia_audit
from paname.perturbators.gaussian import ScikitGaussianNoisePerturbator
from paname.signal_extraction.extractors import LogitsExtractor
from use_cases.sklearn_classifier_synthetic import SKLEARN_CLASSIFIER_SYNTHETIC


# Deliberately distinct from the conftest random state (42) and the use case seed (0) so that
# the value actually passed to the MIA is what makes both runs agree.
MIA_SEED = 1234

# Same noise scale as the other sklearn functional tests.
_NOISE_STD_RATIO = 0.1

# Default RMIA config keeps all reference points (z_sample_fraction=1.0) and never consumes
# its RNG; subsampling makes the test sensitive to the RMIA seed contract.
_RMIA_Z_SAMPLE_FRACTION = 0.5

STOCHASTIC_MIA_NAMES = [
    "NoiseLabelOnlyMIA",
    "direct-attack-model",
    "shadow-attack-model",
    "LiRA",
    "RMIA",
]


def _build_mia(mia_name, model_wrapper, shadow_model_pool, perturbator):
    """Build a fresh MIA instance with the shared explicit seed when the MIA accepts one."""
    if mia_name == "NoiseLabelOnlyMIA":
        return NoiseLabelOnlyMIA(model_wrapper, perturbator=perturbator, seed=MIA_SEED)
    if mia_name == "direct-attack-model":
        return DirectAttackModelMIA(model_wrapper, signal_extractor=LogitsExtractor(), seed=MIA_SEED)
    if mia_name == "shadow-attack-model":
        return AttackModelWithShadowModelsMIA(
            model_wrapper,
            shadow_model_pool=shadow_model_pool,
            signal_extractor=LogitsExtractor(),
            seed=MIA_SEED,
        )
    if mia_name == "LiRA":
        # LiRA has no seed parameter: determinism comes from the seeded shadow model pool.
        return LiRA(model_wrapper, shadow_model_pool=shadow_model_pool)
    if mia_name == "RMIA":
        return RMIA(
            model_wrapper,
            shadow_model_pool=shadow_model_pool,
            z_sample_fraction=_RMIA_Z_SAMPLE_FRACTION,
            seed=MIA_SEED,
        )
    raise ValueError(f"Unknown MIA name: {mia_name}")


@pytest.mark.parametrize("mia_name", STOCHASTIC_MIA_NAMES)
def test_stochastic_mia_same_seed_same_scores(mia_name, tmp_path):
    use_case = SKLEARN_CLASSIFIER_SYNTHETIC

    # Target model wrapper: deterministic (blueprint has a fixed random_state), shared by all runs.
    model_wrapper = use_case.model_wrapper_factory()

    # Shadow model pool: trained once on the calibration dataset and shared by all runs
    # (deterministic given the use case seed).
    assert use_case.calibration_dataset_factory is not None
    assert use_case.shadow_model_pool_factory is not None
    calibration_dataset = use_case.calibration_dataset_factory()
    shadow_model_pool = use_case.shadow_model_pool_factory(calibration_dataset, tmp_path / use_case.name)

    # Noise scale for the label-only robustness attack (depends on the audit data).
    audit_dataset = use_case.audit_dataset_factory()
    perturbation_std = np.mean(np.array(audit_dataset["x"]).std(axis=0)) * _NOISE_STD_RATIO

    mia_scores_per_run = []
    for run_id in range(2):
        # Fresh UNSEEDED perturbator: without the MIA seed contract the two runs would draw
        # different noise and disagree.
        perturbator = ScikitGaussianNoisePerturbator(std=perturbation_std)
        mia = _build_mia(mia_name, model_wrapper, shadow_model_pool, perturbator)

        results = run_mia_audit(use_case, [mia], tmp_path / mia_name / f"run_{run_id}")
        mia_scores = np.array(list(results.values())[0].results["mia_scores"])

        assert len(mia_scores) == len(audit_dataset)
        assert np.all(np.isfinite(mia_scores))
        # Degenerate guard: an all-constant score array would trivially satisfy the equality below.
        assert np.std(mia_scores) > 0, f"{mia_name} produced constant scores"

        mia_scores_per_run.append(mia_scores)

    assert np.array_equal(mia_scores_per_run[0], mia_scores_per_run[1]), (
        f"{mia_name} is not deterministic for the same seed: "
        f"max absolute difference {np.max(np.abs(mia_scores_per_run[0] - mia_scores_per_run[1]))}"
    )
