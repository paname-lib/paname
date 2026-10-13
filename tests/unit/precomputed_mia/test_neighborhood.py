# SPDX-FileCopyrightText: 2026 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Unit tests for :class:`NeighborhoodMIA`.

``compute_mia_score_from_signals`` is pure, so it is exercised from **precomputed**
signals only: no extractor, perturbator, or model is required.
"""

import numpy as np
import pytest

from paname.extraction_techniques.mia.neighborhood import NeighborhoodMIA


class TestComputeMiaScoreFromSignals:
    """Neighborhood score = mean neighbor loss - original loss.

    The mean is taken over *all* neighbor slots when no mask is provided (``None``), and
    over the valid (``True``) slots only when a mask is provided.
    """

    ORIGINAL = np.array([1.0, 2.0, 3.0])
    LOSSES = (
        np.array([4.0, 5.0, 6.0]),
        np.array([8.0, 9.0, 10.0]),
    )

    def test_mean_of_neighbors_minus_original_without_mask(self):
        expected = np.array(
            [
                (4.0 + 8.0) / 2 - 1.0,
                (5.0 + 9.0) / 2 - 2.0,
                (6.0 + 10.0) / 2 - 3.0,
            ]
        )
        scores = NeighborhoodMIA.compute_mia_score_from_signals(self.ORIGINAL, self.LOSSES)
        np.testing.assert_allclose(scores, expected)

    def test_explicit_none_mask_equals_omitted_mask(self):
        with_mask_none = NeighborhoodMIA.compute_mia_score_from_signals(
            self.ORIGINAL, self.LOSSES, None
        )
        without_mask = NeighborhoodMIA.compute_mia_score_from_signals(self.ORIGINAL, self.LOSSES)
        np.testing.assert_allclose(with_mask_none, without_mask)

    def test_all_true_mask_equals_no_mask(self):
        all_true = tuple(np.ones(len(self.ORIGINAL), dtype=bool) for _ in self.LOSSES)
        masked = NeighborhoodMIA.compute_mia_score_from_signals(
            self.ORIGINAL, self.LOSSES, all_true
        )
        unmasked = NeighborhoodMIA.compute_mia_score_from_signals(self.ORIGINAL, self.LOSSES)
        np.testing.assert_allclose(masked, unmasked)

    def test_masked_averaging_over_valid_slots_only(self):
        masks = (
            np.array([True, True, True]),
            np.array([True, True, False]),
        )
        # Sample 2 has only its first slot valid -> mean is LOSSES[0][2].
        expected = np.array(
            [
                (4.0 + 8.0) / 2 - 1.0,
                (5.0 + 9.0) / 2 - 2.0,
                6.0 - 3.0,
            ]
        )
        scores = NeighborhoodMIA.compute_mia_score_from_signals(
            self.ORIGINAL, self.LOSSES, masks
        )
        np.testing.assert_allclose(scores, expected)

    def test_no_valid_neighbor_yields_nan(self):
        masks = (
            np.array([True, False, True]),
            np.array([False, False, True]),
        )
        # Sample 1 has no valid slot -> its score must be NaN.
        scores = NeighborhoodMIA.compute_mia_score_from_signals(
            self.ORIGINAL, self.LOSSES, masks
        )
        assert np.isnan(scores[1])
        assert not np.isnan(scores[0])
        assert not np.isnan(scores[2])

    def test_higher_neighbor_loss_raises_score(self):
        # A larger gap between neighbor loss and original loss yields a higher score.
        original = np.array([1.0, 1.0])
        low = (np.array([1.5, 1.5]),)
        high = (np.array([5.0, 5.0]),)
        s_low = NeighborhoodMIA.compute_mia_score_from_signals(original, low)
        s_high = NeighborhoodMIA.compute_mia_score_from_signals(original, high)
        assert np.all(s_low < s_high)

    def test_shape_matches_n_samples(self):
        rng = np.random.default_rng(0)
        n_samples, num_neighbor = 50, 7
        original = rng.uniform(0.5, 1.5, size=n_samples)
        losses = tuple(rng.uniform(0.5, 1.5, size=n_samples) for _ in range(num_neighbor))
        scores = NeighborhoodMIA.compute_mia_score_from_signals(original, losses)
        assert scores.shape == (n_samples,)

    def test_single_neighbor(self):
        # With a single neighbor, the score is simply (neighbor_loss - original_loss).
        neighbor = (np.array([1.5, 2.5, 3.5]),)
        scores = NeighborhoodMIA.compute_mia_score_from_signals(self.ORIGINAL, neighbor)
        np.testing.assert_allclose(scores, np.array([0.5, 0.5, 0.5]))

    def test_neighbor_length_mismatch_raises(self):
        # A neighbor array that does not line up with the original samples must not
        # silently broadcast; it should raise instead.
        bad = np.array([1.0, 2.0])  # does not match the 3 samples of ORIGINAL
        with pytest.raises(ValueError):
            NeighborhoodMIA.compute_mia_score_from_signals(self.ORIGINAL, (bad,))
