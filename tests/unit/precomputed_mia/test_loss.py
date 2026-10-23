# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Basic attack-logic tests for :class:`LossMIA` on precomputed signals.

These tests exercise ``LossMIA.compute_mia_score_from_signals`` in isolation,
with hand-crafted signals, so they validate the pure attack logic without
requiring a model, dataloader or data acquisition.
"""

import numpy as np
import pytest

from paname.extraction_techniques.mia.loss import LossMIA


def test_output_is_negated_loss():
    loss = np.array([0.5, 1.0, 2.5])
    scores = LossMIA.compute_mia_score_from_signals(target_model_loss=loss)

    assert isinstance(scores, np.ndarray)
    assert scores.dtype == np.float64
    assert scores.shape == (3,)
    np.testing.assert_allclose(scores, -loss)


def test_input_not_mutated():
    loss = np.array([0.5, 1.0, 2.5])
    loss_copy = loss.copy()
    LossMIA.compute_mia_score_from_signals(target_model_loss=loss)

    np.testing.assert_array_equal(loss, loss_copy)


def test_lower_loss_gives_higher_score():
    # Members are expected to have a lower loss => higher (less negative) score.
    loss = np.array([0.1, 0.5, 3.0])
    scores = LossMIA.compute_mia_score_from_signals(target_model_loss=loss)

    assert scores[0] > scores[1] > scores[2]


def test_zero_loss_score():
    scores = LossMIA.compute_mia_score_from_signals(target_model_loss=np.array([0.0]))

    assert scores[0] == pytest.approx(0.0)
