# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Unit tests for the process_logprobs top-k logprobs transforms.

All inputs are synthetic hand-computed arrays: no model fixture is needed.
"""

import numpy as np
import pytest

from paname.signal_extraction.model_wrappers.base import MIN_DECAY_TEMPERATURE, TextSamplingParameters
from paname.signal_extraction.model_wrappers.process_logprobs import (
    scale_logprobs_temperature,
    truncate_logprobs_top_p,
)
from paname.typing import TopKLogProbsSignalBatch


def make_batch(rows: list[list[float]]) -> TopKLogProbsSignalBatch:
    """A one-sequence batch with distinct dummy token ids per (position, rank)."""
    logprobs = np.asarray(rows, dtype=np.float64)
    n_positions, top_k = logprobs.shape
    token_ids = np.arange(n_positions * top_k, dtype=np.int64).reshape(n_positions, top_k)
    return [(token_ids, logprobs)]


## ---------------------------------------------------------
## scale_logprobs_temperature
## ---------------------------------------------------------


def test_temperature_constant_schedule():
    batch = make_batch([[-1.0, -2.0], [-0.5, -1.5], [-3.0, -0.1]])
    params = TextSamplingParameters(initial_temp=0.5)

    result = scale_logprobs_temperature(batch, params)

    np.testing.assert_allclose(result[0][1], [[-2.0, -4.0], [-1.0, -3.0], [-6.0, -0.2]])


def test_temperature_constant_below_clamp_not_clamped():
    # A constant schedule is not a decaying one, so MIN_DECAY_TEMPERATURE does not apply.
    batch = make_batch([[-1.0, -2.0]])
    params = TextSamplingParameters(initial_temp=0.005)

    result = scale_logprobs_temperature(batch, params)

    np.testing.assert_allclose(result[0][1], [[-200.0, -400.0]])


def test_temperature_decaying_schedule():
    # initial=2.0, final=0.5, 3 positions -> temps [2.0, 1.25, 0.5]
    batch = make_batch([[-2.0, -1.0], [-2.0, -1.0], [-2.0, -1.0]])
    params = TextSamplingParameters(initial_temp=2.0, final_temp=0.5)

    result = scale_logprobs_temperature(batch, params)

    np.testing.assert_allclose(result[0][1], [[-1.0, -0.5], [-1.6, -0.8], [-4.0, -2.0]])


def test_temperature_decaying_clamped_to_min():
    # final_temp=0 reads as "decay to near-greedy": the last position is clamped.
    batch = make_batch([[-1.0, -2.0], [-1.0, -2.0]])
    params = TextSamplingParameters(initial_temp=1.0, final_temp=0.0)

    result = scale_logprobs_temperature(batch, params)

    expected = [[-1.0, -2.0], [-1.0 / MIN_DECAY_TEMPERATURE, -2.0 / MIN_DECAY_TEMPERATURE]]
    np.testing.assert_allclose(result[0][1], expected)


def test_temperature_single_position_holds_initial():
    batch = make_batch([[-2.0, -1.0]])
    params = TextSamplingParameters(initial_temp=2.0, final_temp=0.5)

    result = scale_logprobs_temperature(batch, params)

    np.testing.assert_allclose(result[0][1], [[-1.0, -0.5]])


def test_temperature_ragged_batch_sequences_scale_independently():
    seq1 = (np.array([[10, 11], [12, 13]]), np.array([[-2.0, -1.0], [-1.0, -0.5]]))
    seq2 = (np.array([[14, 15]]), np.array([[-2.0, -1.0]]))
    params = TextSamplingParameters(initial_temp=2.0, final_temp=0.5)

    result = scale_logprobs_temperature([seq1, seq2], params)

    # seq1 (2 positions): temps [2.0, 0.5]; seq2 (1 position): temp [2.0]
    np.testing.assert_allclose(result[0][1], [[-1.0, -0.5], [-2.0, -1.0]])
    np.testing.assert_allclose(result[1][1], [[-1.0, -0.5]])
    np.testing.assert_array_equal(result[0][0], seq1[0])
    np.testing.assert_array_equal(result[1][0], seq2[0])


def test_temperature_greedy_raises():
    batch = make_batch([[-1.0, -2.0]])
    params = TextSamplingParameters(initial_temp=0.0)

    with pytest.raises(ValueError, match="temperature 0"):
        scale_logprobs_temperature(batch, params)


def test_temperature_token_ids_passed_through_input_untouched():
    batch = make_batch([[-1.0, -2.0], [-0.5, -1.5]])
    original_ids = batch[0][0].copy()
    original_logprobs = batch[0][1].copy()

    result = scale_logprobs_temperature(batch, TextSamplingParameters(initial_temp=2.0))

    np.testing.assert_array_equal(result[0][0], original_ids)
    np.testing.assert_array_equal(batch[0][1], original_logprobs)


## ---------------------------------------------------------
## truncate_logprobs_top_p
## ---------------------------------------------------------


def test_top_p_one_is_identity():
    batch = make_batch([[-1.0, -2.0], [-0.5, -1.5]])

    result = truncate_logprobs_top_p(batch, TextSamplingParameters())

    assert result is batch


def test_top_p_keeps_smallest_reaching_prefix():
    # probabilities [0.5, 0.3, 0.2] -> cumulative mass [0.5, 0.8, 1.0]
    logprobs = np.log([0.5, 0.3, 0.2])
    batch = make_batch([logprobs.tolist(), logprobs.tolist()])

    result = truncate_logprobs_top_p(batch, TextSamplingParameters(top_p=0.6))

    expected = np.array([[logprobs[0], logprobs[1], -np.inf]] * 2)
    np.testing.assert_allclose(result[0][1], expected)


def test_top_p_below_first_token_mass_keeps_rank_0_only():
    logprobs = np.log([0.5, 0.3, 0.2])
    batch = make_batch([logprobs.tolist()])

    result = truncate_logprobs_top_p(batch, TextSamplingParameters(top_p=0.49))

    expected = np.array([[logprobs[0], -np.inf, -np.inf]])
    np.testing.assert_allclose(result[0][1], expected)


def test_top_p_above_total_topk_mass_keeps_all():
    logprobs = np.log([0.4, 0.3, 0.2])  # top-k mass 0.9 < 0.95
    batch = make_batch([logprobs.tolist()])

    result = truncate_logprobs_top_p(batch, TextSamplingParameters(top_p=0.95))

    np.testing.assert_allclose(result[0][1], logprobs.reshape(1, -1))


def test_top_p_token_ids_passed_through_input_untouched():
    batch = make_batch([[-1.0, -2.0, -3.0], [-0.5, -1.5, -2.5]])
    original_ids = batch[0][0].copy()
    original_logprobs = batch[0][1].copy()

    result = truncate_logprobs_top_p(batch, TextSamplingParameters(top_p=0.5))

    np.testing.assert_array_equal(result[0][0], original_ids)
    np.testing.assert_array_equal(batch[0][1], original_logprobs)


## ---------------------------------------------------------
## composition
## ---------------------------------------------------------


def test_scale_then_truncate_compose():
    # probs [0.9, 0.07, 0.03]: T=0.5 sharpens the row to mass [0.81, ~0.005, ~0.001],
    # so top_p=0.7 keeps rank 0 only, at the scaled (halved-log) value.
    logprobs = np.log([0.9, 0.07, 0.03])
    batch = make_batch([logprobs.tolist()])
    params = TextSamplingParameters(initial_temp=0.5, top_p=0.7)

    result = truncate_logprobs_top_p(scale_logprobs_temperature(batch, params), params)

    expected = np.array([[logprobs[0] / 0.5, -np.inf, -np.inf]])
    np.testing.assert_allclose(result[0][1], expected)
