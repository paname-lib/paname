# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Basic attack-logic tests for :class:`RMIA` on precomputed signals."""

import numpy as np

from paname.extraction_techniques.mia.shadow_models.attacks.rmia import RMIA


TEMPERATURE = 2.0
ONLINE = False
OFFLINE_A = 0.33
GAMMA = 2.0
EPSILON = 1e-6


def _synthetic(n_samples=3, n_classes=3, n_shadow=4, seed=0):
    """Deterministic synthetic logits for a small offline test."""
    rng = np.random.default_rng(seed)
    target_logits = rng.normal(size=(n_samples, n_classes))
    shadow_logits = tuple(rng.normal(size=(n_samples, n_classes)) for _ in range(n_shadow))
    labels = np.array([0, 1, 2])
    return target_logits, shadow_logits, labels


def _expected_rmia(target_logits, shadow_logits, labels, ratio_z, temperature, online, offline_a, gamma, epsilon):
    """Recompute the RMIA score following the documented pipeline."""
    target_probs = RMIA._get_confidences(target_logits, labels, temperature)
    shadow_probs = np.stack(
        [RMIA._get_confidences(shadow_logits[i], labels, temperature) for i in range(len(shadow_logits))]
    )
    pr_x = RMIA._compute_marginal(shadow_probs, mask=None, online=online, offline_a=offline_a)
    ratio_x = target_probs / (pr_x + epsilon)
    return RMIA._score_ratios(ratio_x, ratio_z, epsilon=epsilon, gamma=gamma)


def test_offline_matches_documented_formula():
    target_logits, shadow_logits, labels = _synthetic()
    ratio_z = np.array([0.5, 1.0, 2.0])

    expected = _expected_rmia(
        target_logits, shadow_logits, labels, ratio_z, TEMPERATURE, ONLINE, OFFLINE_A, GAMMA, EPSILON
    )
    scores = RMIA.compute_mia_score_from_signals(
        target_logits,
        shadow_logits,
        labels,
        ratio_z,
        temperature=TEMPERATURE,
        online=ONLINE,
        offline_a=OFFLINE_A,
        gamma=GAMMA,
        epsilon=EPSILON,
    )

    assert scores.shape == (len(labels),)
    np.testing.assert_allclose(scores, expected, rtol=1e-6)


def test_confident_target_scores_higher():
    labels = np.array([0, 1])
    shadow_logits = (
        np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]),
        np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
    )
    # Sample 0 strongly favours its true class; sample 1 is flat/ambiguous.
    target_logits = np.array([[10.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    ratio_z = np.array([0.5, 1.0])

    scores = RMIA.compute_mia_score_from_signals(
        target_logits,
        shadow_logits,
        labels,
        ratio_z,
        temperature=TEMPERATURE,
        online=ONLINE,
        offline_a=OFFLINE_A,
        gamma=GAMMA,
        epsilon=EPSILON,
    )

    assert scores[0] > scores[1]


def test_gamma_increases_strictness():
    target_logits, shadow_logits, labels = _synthetic()
    ratio_z = np.array([0.5, 1.0, 2.0])

    scores_low = RMIA.compute_mia_score_from_signals(
        target_logits,
        shadow_logits,
        labels,
        ratio_z,
        temperature=TEMPERATURE,
        online=ONLINE,
        offline_a=OFFLINE_A,
        gamma=0.5,
        epsilon=EPSILON,
    )
    scores_high = RMIA.compute_mia_score_from_signals(
        target_logits,
        shadow_logits,
        labels,
        ratio_z,
        temperature=TEMPERATURE,
        online=ONLINE,
        offline_a=OFFLINE_A,
        gamma=5.0,
        epsilon=EPSILON,
    )

    assert np.all(scores_high <= scores_low)


def test_scores_are_fractions_in_unit_range():
    target_logits, shadow_logits, labels = _synthetic()
    ratio_z = np.array([0.5, 1.0, 2.0])

    scores = RMIA.compute_mia_score_from_signals(
        target_logits,
        shadow_logits,
        labels,
        ratio_z,
        temperature=TEMPERATURE,
        online=ONLINE,
        offline_a=OFFLINE_A,
        gamma=GAMMA,
        epsilon=EPSILON,
    )

    assert isinstance(scores, np.ndarray)
    assert np.all(scores >= 0.0)
    assert np.all(scores <= 1.0)
