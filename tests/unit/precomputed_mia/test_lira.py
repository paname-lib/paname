# SPDX-FileCopyrightText: 2026 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""LiRA mathematics through its public scoring method only."""

import numpy as np
import pytest
from scipy.stats import norm

from paname.config import EPSILON
from paname.extraction_techniques.mia.shadow_models.attacks.lira import LiRA


@pytest.mark.parametrize("n_shadow", [4, 63, 64])
@pytest.mark.parametrize("online", [False, True])
def test_gaussian_scores_with_pooled_or_per_sample_variance(n_shadow, online):
    # With two classes and label 0, rescaling is log(p / (1-p)).
    # The second sample deliberately has a different mean and variance.
    probabilities = np.tile([[0.2, 0.4], [0.4, 0.6], [0.6, 0.8], [0.8, 0.9]], (16, 1))[:n_shadow]
    known_log_odds = np.tile(np.log([[1 / 4, 2 / 3], [2 / 3, 3 / 2], [3 / 2, 4], [4, 9]]), (16, 1))[:n_shadow]
    target_logits = np.log([[0.5, 0.5], [0.8, 0.2]])
    target_log_odds = np.log([1.0, 4.0])
    shadow_logits = tuple(np.log(np.column_stack((p, 1 - p))) for p in probabilities)
    out_mask = np.tile([[True, False], [True, False], [False, True], [False, True]], (16, 1))[:n_shadow]

    def distribution(mask):
        means = np.array([known_log_odds[mask[:, i], i].mean() for i in range(2)])
        if n_shadow >= 64:
            stds = np.array([known_log_odds[mask[:, i], i].std() for i in range(2)])
        elif online:
            # Pooled masked variance is measured around each sample's mean.
            residuals = (known_log_odds - means)[mask]
            stds = np.full(2, np.sqrt(np.mean(residuals**2)))
        else:
            stds = np.full(2, known_log_odds.std())
        return means, stds + EPSILON

    if online:
        mean_in, std_in = distribution(~out_mask)
        mean_out, std_out = distribution(out_mask)
        expected = norm.logpdf(target_log_odds, mean_in, std_in) - norm.logpdf(target_log_odds, mean_out, std_out)
    else:
        mean_out, std_out = distribution(np.ones_like(out_mask))
        expected = norm.logcdf(target_log_odds, mean_out, std_out)

    scores = LiRA.compute_mia_score_from_signals(
        target_logits,
        shadow_logits,
        np.array([0, 0]),
        online=online,
        out_mask=out_mask if online else None,
    )

    np.testing.assert_allclose(scores, expected, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("mask_kwargs", [{}, {"out_mask": None}])
def test_online_requires_out_mask(mask_kwargs):
    with pytest.raises(ValueError, match="out_mask is required when online=True"):
        LiRA.compute_mia_score_from_signals(
            np.zeros((1, 2)), (np.zeros((1, 2)),), np.array([0]), online=True, **mask_kwargs
        )


@pytest.mark.parametrize("out_mask", [np.ones((4, 2), dtype=bool), np.zeros((4, 2), dtype=bool)])
def test_online_rejects_missing_in_or_out_models(out_mask):
    with pytest.raises(ValueError, match="zero contributing shadow models"):
        LiRA.compute_mia_score_from_signals(
            np.zeros((2, 2)),
            tuple(np.zeros((2, 2)) for _ in range(4)),
            np.array([0, 1]),
            online=True,
            out_mask=out_mask,
        )


def test_offline_mask_excludes_in_models():
    # Only the two zero-logit OUT models count: target at their mean has CDF 1/2.
    scores = LiRA.compute_mia_score_from_signals(
        np.zeros((1, 2)),
        (np.zeros((1, 2)), np.zeros((1, 2)), np.array([[8.0, 0.0]])),
        np.array([0]),
        online=False,
        out_mask=np.array([[True], [True], [False]]),
    )
    np.testing.assert_allclose(scores, [-np.log(2.0)])


def test_confident_target_scores_higher_than_ambiguous():
    shadows = tuple(np.array([[value, 0.0], [value, 0.0]]) for value in (-1.0, 0.0, 1.0))
    scores = LiRA.compute_mia_score_from_signals(
        np.array([[2.0, 0.0], [-2.0, 0.0]]),
        shadows,
        np.array([0, 0]),
        online=False,
    )
    assert scores[0] > scores[1]


@pytest.mark.parametrize("binary_shape", [(2,), (2, 1)])
def test_single_logit_binary_classifier_uses_true_labels(binary_shape):
    scores = LiRA.compute_mia_score_from_signals(
        np.array([2.0, 2.0]).reshape(binary_shape),
        tuple(np.full(binary_shape, value) for value in (-1.0, 0.0, 1.0)),
        np.array([1, 0]),
        online=False,
    )
    # Label 1 sees log-odds +2, label 0 sees -2; pooled std is sqrt(2/3).
    expected = norm.logcdf(np.array([2.0, -2.0]), 0.0, np.sqrt(2 / 3) + EPSILON)
    np.testing.assert_allclose(scores, expected, atol=1e-12)
