# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Basic attack-logic tests for :class:`GradientMIA` on precomputed signals.

These tests exercise ``GradientMIA.compute_mia_score_from_signals`` in isolation,
with hand-crafted signals, so they validate the pure attack logic without
requiring a model, dataloader or data acquisition.
"""

import numpy as np
import pytest

from paname.extraction_techniques.mia.gradient import GradientMIA


def test_output_is_negated_gradient_norm():
    grad_norm = np.array([0.5, 1.0, 2.5])
    scores = GradientMIA.compute_mia_score_from_signals(target_model_gradient_norm=grad_norm)

    assert isinstance(scores, np.ndarray)
    assert scores.dtype == np.float64
    assert scores.shape == (3,)
    np.testing.assert_allclose(scores, -grad_norm)


def test_input_not_mutated():
    grad_norm = np.array([0.5, 1.0, 2.5])
    grad_norm_copy = grad_norm.copy()
    GradientMIA.compute_mia_score_from_signals(target_model_gradient_norm=grad_norm)

    np.testing.assert_array_equal(grad_norm, grad_norm_copy)


def test_lower_grad_norm_gives_higher_score():
    # Members are expected to have a lower loss => higher (less negative) score.
    grad_norm = np.array([0.1, 0.5, 3.0])
    scores = GradientMIA.compute_mia_score_from_signals(target_model_gradient_norm=grad_norm)

    assert scores[0] > scores[1] > scores[2]


def test_zero_grad_score():
    scores = GradientMIA.compute_mia_score_from_signals(target_model_gradient_norm=np.array([0.0]))

    assert scores[0] == pytest.approx(0.0)
