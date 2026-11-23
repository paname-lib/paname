# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Basic attack-logic tests for :class:`MinKProbMIA` on precomputed signals."""

import numpy as np
import pytest

from paname.extraction_techniques.mia.min_k_prob import MinKProbMIA


def test_min_k_keeps_k_percent_tail():
    # 5 tokens, k=20 => keep the single smallest token.
    logprobs = [np.array([-1.0, -3.0, -5.0, -7.0, -9.0])]
    scores = MinKProbMIA.compute_mia_score_from_signals(target_model_causal_logprobs=logprobs, k=20)

    np.testing.assert_allclose(scores, np.array([-9.0]))


def test_k_100_averages_all_tokens():
    arr = np.array([-1.0, -3.0, -5.0, -7.0, -9.0])
    scores = MinKProbMIA.compute_mia_score_from_signals([arr], k=100)

    assert scores[0] == pytest.approx(arr.mean())


def test_minimal_k_still_keeps_one_token():
    arr = np.array([-1.0, -2.0, -3.0])
    scores = MinKProbMIA.compute_mia_score_from_signals([arr], k=1)

    assert scores[0] == pytest.approx(-3.0)


def test_multiple_samples_shape():
    logprobs = [np.array([-1.0, -2.0]), np.array([-3.0, -4.0, -5.0])]
    scores = MinKProbMIA.compute_mia_score_from_signals(logprobs, k=50)

    assert scores.shape == (2,)
    # sample0: sorted [-2, -1], keep 1 (int(2*0.5)) => -2
    # sample1: sorted [-5, -4, -3], keep 1 (int(3*0.5)) => -5
    assert scores[0] == pytest.approx(-2.0)
    assert scores[1] == pytest.approx(-5.0)


def test_input_not_mutated():
    logprobs = [np.array([-1.0, -3.0, -2.0])]
    copies = [arr.copy() for arr in logprobs]

    MinKProbMIA.compute_mia_score_from_signals(logprobs, k=50)

    for arr, copy in zip(logprobs, copies, strict=True):
        np.testing.assert_array_equal(arr, copy)


def test_parameters_expose_k():
    mia = MinKProbMIA(model_wrapper=None, k=10)  # type: ignore
    assert mia._parameters == {"k": 10}
