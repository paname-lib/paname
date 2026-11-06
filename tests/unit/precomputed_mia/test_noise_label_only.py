# SPDX-FileCopyrightText: 2026 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Unit tests for :class:`NoiseLabelOnlyMIA`.

``compute_mia_score_from_signals`` is pure, so it is exercised from **precomputed**
signals only: no extractor, perturbator, or model is required.
"""

import numpy as np
import pytest

from paname.extraction_techniques.mia.noise_label_only import NoiseLabelOnlyMIA


class TestComputeMiaScoreFromSignals:
    """Robustness = mean fraction of perturbations whose predicted label matches the truth."""

    TRUE = np.array([0, 1, 1, 0])

    def test_all_robust(self):
        perturbated = tuple([self.TRUE.copy() for _ in range(4)])
        scores = NoiseLabelOnlyMIA.compute_mia_score_from_signals(self.TRUE, perturbated)
        np.testing.assert_allclose(scores, np.ones(4))

    def test_all_wrong(self):
        perturbated = tuple([1 - self.TRUE for _ in range(4)])
        scores = NoiseLabelOnlyMIA.compute_mia_score_from_signals(self.TRUE, perturbated)
        np.testing.assert_allclose(scores, np.zeros(4))

    def test_mixed(self):
        perturbated = (
            np.array([0, 1, 1, 1]),
            np.array([1, 1, 0, 1]),
            np.array([0, 1, 0, 1]),
            np.array([0, 1, 1, 0]),
        )
        # Per-sample correct counts: [1+0+1+1, 1+1+1+1, 1+0+0+1, 0+0+0+1] = [3, 4, 2, 1] over 4.
        expected = np.array([0.75, 1.0, 0.5, 0.25])
        scores = NoiseLabelOnlyMIA.compute_mia_score_from_signals(self.TRUE, perturbated)
        np.testing.assert_allclose(scores, expected)

    def test_shape_and_bounds(self):
        rng = np.random.default_rng(0)
        true = rng.integers(0, 5, size=50)
        num_queries = 7
        perturbated = tuple(rng.integers(0, 5, size=50) for _ in range(num_queries))
        scores = NoiseLabelOnlyMIA.compute_mia_score_from_signals(true, perturbated)
        assert scores.shape == (50,)
        assert np.all((scores >= 0) & (scores <= 1))

    def test_length_mismatch_raises(self):
        bad = np.array([0, 1])  # does not match the 4 samples of TRUE
        with pytest.raises(ValueError):
            NoiseLabelOnlyMIA.compute_mia_score_from_signals(self.TRUE, (bad,))
