# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Basic attack-logic tests for :class:`PerplexityMIA` on precomputed signals."""

import numpy as np
import pytest

from paname.extraction_techniques.mia.perplexity import PerplexityMIA


def test_negated_perplexity_exact():
    # A sequence of two tokens each with log-prob log(0.5):
    # mean = log(0.5), perplexity = exp(-log(0.5)) = 2, score = -2.
    logprobs = [np.full(2, np.log(0.5))]
    scores = PerplexityMIA.compute_mia_score_from_signals(target_model_causal_logprobs=logprobs)

    assert scores.shape == (1,)
    assert scores[0] == pytest.approx(-2.0)


def test_single_tokens_and_multiple_samples():
    logprobs = [np.array([np.log(0.5)]), np.array([np.log(0.1), np.log(0.2)])]
    scores = PerplexityMIA.compute_mia_score_from_signals(target_model_causal_logprobs=logprobs)

    assert scores.shape == (2,)
    assert scores[0] == pytest.approx(-2.0)
    expected = -np.exp(-(np.log(0.1) + np.log(0.2)) / 2)
    assert scores[1] == pytest.approx(expected)


def test_higher_logprobs_give_higher_score():
    logprobs = [np.full(2, np.log(0.5)), np.full(2, np.log(0.01))]
    scores = PerplexityMIA.compute_mia_score_from_signals(target_model_causal_logprobs=logprobs)

    assert scores[0] > scores[1]


def test_input_not_mutated():
    logprobs = [np.array([np.log(0.2), np.log(0.3)])]
    copies = [arr.copy() for arr in logprobs]

    PerplexityMIA.compute_mia_score_from_signals(target_model_causal_logprobs=logprobs)

    for arr, copy in zip(logprobs, copies, strict=True):
        np.testing.assert_array_equal(arr, copy)
