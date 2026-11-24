# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Basic attack-logic tests for :class:`ReferenceBasedMIA` on precomputed signals."""

import numpy as np
import pytest

from paname.extraction_techniques.mia.reference_based import ReferenceBasedMIA


def test_score_is_signal_difference():
    target_signal = np.array([1.0, 2.0, 3.0])
    reference_signal = np.array([2.0, 1.0, 4.0])

    scores = ReferenceBasedMIA.compute_mia_score_from_signals(
        target_model_signal=target_signal, reference_model_signal=reference_signal
    )

    assert isinstance(scores, np.ndarray)
    assert scores.shape == (3,)
    np.testing.assert_allclose(scores, reference_signal - target_signal)


def test_equal_signales_give_zero():
    scores = ReferenceBasedMIA.compute_mia_score_from_signals(
        target_model_signal=np.array([1.5]), reference_model_signal=np.array([1.5])
    )

    assert scores[0] == pytest.approx(0.0)


def test_memorized_point_scores_positive():
    # A point the target model "memorized" has target loss << reference loss,
    # yielding a positive membership score. The reverse yields a negative score.
    target_signal = np.array([0.2, 2.0])
    reference_signal = np.array([2.5, 1.0])

    scores = ReferenceBasedMIA.compute_mia_score_from_signals(
        target_model_signal=target_signal, reference_model_signal=reference_signal
    )

    assert scores[0] > 0.0
    assert scores[1] < 0.0


def test_length_mismatch_raises():
    with pytest.raises(AssertionError):
        ReferenceBasedMIA.compute_mia_score_from_signals(
            target_model_signal=np.array([1.0, 2.0]), reference_model_signal=np.array([1.0])
        )
