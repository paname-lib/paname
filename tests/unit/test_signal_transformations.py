# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Unit tests for :func:`paname.signal_extraction.utils.signal_transformations.causal_logprobs_to_loss`.

All inputs are synthetic hand-computed arrays, no model fixture is needed.
"""

import numpy as np
import pytest

from paname.signal_extraction.utils.signal_transformations import causal_logprobs_to_loss


def test_loss_is_negated_mean_logprob():
    # logprob = log(0.5) on both tokens -> mean logprob = log(0.5), loss = -mean = -log(0.5).
    logprobs = [np.full(2, np.log(0.5))]
    losses = causal_logprobs_to_loss(logprobs)

    assert losses.shape == (1,)
    assert losses[0] == pytest.approx(-np.log(0.5))


def test_multiple_sequences_of_varying_length():
    logprobs = [
        np.array([np.log(0.5), np.log(0.5)]),
        np.array([np.log(0.1), np.log(0.2), np.log(0.4)]),
    ]
    losses = causal_logprobs_to_loss(logprobs)

    assert losses.shape == (2,)
    assert losses[0] == pytest.approx(-np.mean([np.log(0.5), np.log(0.5)]))
    assert losses[1] == pytest.approx(-np.mean([np.log(0.1), np.log(0.2), np.log(0.4)]))


def test_higher_logprobs_give_lower_loss():
    easy = [np.full(2, np.log(0.9))]
    hard = [np.full(2, np.log(0.01))]

    assert causal_logprobs_to_loss(easy)[0] < causal_logprobs_to_loss(hard)[0]


def test_input_not_mutated():
    logprobs = [np.array([np.log(0.2), np.log(0.3)])]
    copies = [arr.copy() for arr in logprobs]

    causal_logprobs_to_loss(logprobs)

    for arr, copy in zip(logprobs, copies, strict=True):
        np.testing.assert_array_equal(arr, copy)


def test_empty_sequence_raises():
    with pytest.raises(ValueError, match="has no tokens"):
        causal_logprobs_to_loss([np.array([])])
