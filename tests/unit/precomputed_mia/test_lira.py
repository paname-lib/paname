# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Basic attack-logic tests for :class:`LiRA` on precomputed signals."""

import numpy as np
import pytest
from scipy.stats import norm

from paname.config import EPSILON
from paname.extraction_techniques.mia.shadow_models.attacks.lira import LiRA


def test_estimate_gaussian_shadow_distribution_raises_on_zero_count():
    shadow_scores = np.array([[0.1, 0.2], [0.3, 0.4]])
    mask = np.array([[True, False], [True, False]])

    with pytest.raises(ValueError, match="zero contributing shadow models"):
        LiRA._estimate_gaussian_shadow_distribution(shadow_scores, mask)


def _synthetic_signals(n_shadow=4, n_samples=3, n_classes=3, seed=0):
    """Deterministic synthetic logits for a small offline test."""
    rng = np.random.default_rng(seed)
    target_logits = rng.normal(size=(n_samples, n_classes))
    shadow_logits = tuple(rng.normal(size=(n_samples, n_classes)) for _ in range(n_shadow))
    labels = np.array([0, 1, 2])
    return target_logits, shadow_logits, labels


def test_offline_equals_gaussian_logcdf():
    target_logits, shadow_logits, labels = _synthetic_signals()

    scores = LiRA.compute_mia_score_from_signals(target_logits, shadow_logits, labels, online=False, out_mask=None)

    # Offline mode is a 1-sided test where pr_in = 0, so the score equals
    # the log-CDF of the OUT distribution (all shadows treated as OUT).
    target_rescaled = LiRA._rescale_logits(target_logits, labels)
    shadow_rescaled = np.stack([LiRA._rescale_logits(shadow_logits[i], labels) for i in range(len(shadow_logits))])

    # n_shadow < lira_fix_var_threshold => pooled scalar std
    mean = np.mean(shadow_rescaled, axis=0)
    std = np.full(len(labels), np.std(shadow_rescaled))
    expected = norm.logcdf(target_rescaled, mean, std + EPSILON)

    assert scores.shape == (len(labels),)
    np.testing.assert_allclose(scores, expected, rtol=1e-6)


@pytest.mark.parametrize("mask_kwargs", [{}, {"out_mask": None}])
def test_online_requires_out_mask(mask_kwargs):
    target_logits, shadow_logits, labels = _synthetic_signals()

    with pytest.raises(ValueError, match="out_mask is required when online=True"):
        LiRA.compute_mia_score_from_signals(target_logits, shadow_logits, labels, online=True, **mask_kwargs)


def test_online_uses_two_sided_test():
    target_logits, shadow_logits, labels = _synthetic_signals()
    out_mask = np.array(
        [
            [True, False, True],
            [True, True, False],
            [False, True, True],
            [True, True, True],
        ]
    )  # shape (n_shadow, n_samples)

    scores = LiRA.compute_mia_score_from_signals(target_logits, shadow_logits, labels, online=True, out_mask=out_mask)

    target_rescaled = LiRA._rescale_logits(target_logits, labels)
    shadow_rescaled = np.stack([LiRA._rescale_logits(shadow_logits[i], labels) for i in range(len(shadow_logits))])

    # OUT distribution (n_shadow < threshold => pooled scalar std)
    count_out = np.sum(out_mask, axis=0)
    mean_out = np.sum(shadow_rescaled * out_mask, axis=0) / count_out
    residuals_out = (shadow_rescaled - mean_out) * out_mask
    var_out = np.sum(residuals_out**2) / np.sum(out_mask)
    std_out = np.full(len(labels), np.sqrt(var_out))

    # IN distribution
    in_mask = ~out_mask
    count_in = np.sum(in_mask, axis=0)
    mean_in = np.sum(shadow_rescaled * in_mask, axis=0) / count_in
    residuals_in = (shadow_rescaled - mean_in) * in_mask
    var_in = np.sum(residuals_in**2) / np.sum(in_mask)
    std_in = np.full(len(labels), np.sqrt(var_in))

    expected = norm.logpdf(target_rescaled, mean_in, std_in + EPSILON) - norm.logpdf(
        target_rescaled, mean_out, std_out + EPSILON
    )

    assert scores.shape == (len(labels),)
    np.testing.assert_allclose(scores, expected, rtol=1e-6)


def test_confident_target_scores_higher_than_ambiguous():
    # Offline score = logCDF(rescaled logits | OUT), which is increasing in the
    # target model's confidence on the true label.
    labels = np.array([0, 1])
    shadow_logits = (
        np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]),
        np.array([[0.5, 0.0, 0.0], [0.0, 0.0, 0.5]]),
        np.array([[0.8, 0.0, 0.0], [0.0, 0.0, 0.8]]),
    )
    # Sample 0 is very confident on its true label (0); sample 1 is ambiguous
    # on its true label (1).
    target_logits = np.array([[5.0, 0.0, 0.0], [0.0, -5.0, 0.0]])

    scores = LiRA.compute_mia_score_from_signals(target_logits, shadow_logits, labels, online=False, out_mask=None)

    assert scores[0] > scores[1]
