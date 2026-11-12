# SPDX-FileCopyrightText: 2026 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""RMIA expectations derived independently from small probabilities."""

import numpy as np
import pytest

from paname.config import EPSILON
from paname.extraction_techniques.mia.shadow_models.attacks.rmia import RMIA


@pytest.mark.parametrize("online", [False, True])
@pytest.mark.parametrize("offline_a", [0.0, 0.33, 1.0])
@pytest.mark.parametrize("temperature", [1.0, 2.0])
def test_scores_match_hand_computed_likelihood_ratios(online, offline_a, temperature):
    # Scaling these logits by temperature recovers probabilities [1/4, 3/4].
    target_logits = temperature * np.log([[0.25, 0.75], [0.25, 0.75]])
    shadow_logits = tuple(temperature * np.log([[p, 1 - p], [p, 1 - p]]) for p in (0.2, 0.4))
    labels = np.array([0, 1])
    ratio_z = np.array([0.1, 0.4, 0.8, 1.2, 2.0])
    # The two samples have shadow means 0.3 and 0.7 respectively.
    marginal = np.array([0.3, 0.7])
    if not online:
        marginal = 0.5 * ((1 + offline_a) * marginal + (1 - offline_a))
    ratios = np.array([0.25, 0.75]) / (marginal + EPSILON)
    # Count pairwise comparisons explicitly; do not call any RMIA helpers.
    expected = np.array([sum(r / (z + EPSILON) > 1.0 for z in ratio_z) / 5 for r in ratios])

    scores = RMIA.compute_mia_score_from_signals(
        target_logits,
        shadow_logits,
        labels,
        ratio_z,
        temperature=temperature,
        online=online,
        offline_a=offline_a,
        gamma=1.0,
        epsilon=EPSILON,
    )

    np.testing.assert_array_equal(scores, expected)


@pytest.mark.parametrize("gamma, expected", [(0.5, [0.5, 0.75]), (1.0, [0.25, 0.75]), (3.0, [0.0, 0.25])])
def test_gamma_changes_comparison_threshold(gamma, expected):
    scores = RMIA.compute_mia_score_from_signals(
        np.log([[0.25, 0.75], [0.75, 0.25]]),
        (np.zeros((2, 2)),),
        np.array([0, 0]),
        np.array([0.2, 0.6, 0.8, 2.0]),
        temperature=1.0,
        online=False,
        offline_a=0.0,
        gamma=gamma,
        epsilon=EPSILON,
    )
    np.testing.assert_array_equal(scores, expected)


@pytest.mark.parametrize("temperature, expected", [(1.0, [1.0]), (2.0, [0.0])])
def test_temperature_changes_target_confidence(temperature, expected):
    scores = RMIA.compute_mia_score_from_signals(
        target_logits=np.log([[0.1, 0.9]]),
        shadow_logits=(np.zeros((1, 2)),),
        labels=np.array([1]),
        ratio_z=np.array([1.0]),
        online=False,
        offline_a=0.0,
        gamma=1.0,
        epsilon=EPSILON,
        temperature=temperature,
    )
    # At T=1 confidence is .9 > marginal .75; at T=2 confidence is .75.
    np.testing.assert_array_equal(scores, expected)


def test_pairwise_threshold_is_strict():
    scores = RMIA.compute_mia_score_from_signals(
        np.zeros((1, 2)),
        (np.zeros((1, 2)),),
        np.array([0]),
        np.array([1.0]),
        temperature=1.0,
        online=True,
        offline_a=0.0,
        gamma=1.0,
        epsilon=0.0,
    )
    np.testing.assert_array_equal(scores, [0.0])
