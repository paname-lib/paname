# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Unit tests for the process_logprobs top-k logprobs transforms.

All inputs are synthetic hand-computed arrays: no model fixture is needed.
"""

import numpy as np
import pytest

from paname.signal_extraction.utils.process_logprobs import (
    log_probs_of_tokens,
    scale_logprobs_temperature,
    truncate_logprobs_top_p,
)
from paname.signal_extraction.utils.text_generation import MIN_DECAY_TEMPERATURE, TextSamplingParameters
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


@pytest.mark.parametrize("top_p", [0.0, -0.1, 1.1, float("nan")])
def test_top_p_invalid_cutoff_raises(top_p):
    batch = make_batch([[-1.0, -2.0]])
    with pytest.raises(ValueError, match="top_p must be"):
        truncate_logprobs_top_p(batch, top_p=top_p)


def test_top_p_one_is_identity():
    batch = make_batch([[-1.0, -2.0], [-0.5, -1.5]])

    result = truncate_logprobs_top_p(batch, top_p=1.0)

    assert result is batch


def test_top_p_keeps_smallest_reaching_prefix():
    # probabilities [0.5, 0.3, 0.2] -> cumulative mass [0.5, 0.8, 1.0]
    logprobs = np.log([0.5, 0.3, 0.2])
    batch = make_batch([logprobs.tolist(), logprobs.tolist()])

    result = truncate_logprobs_top_p(batch, top_p=0.6)

    expected = np.array([[logprobs[0], logprobs[1], -np.inf]] * 2)
    np.testing.assert_allclose(result[0][1], expected)


def test_top_p_below_first_token_mass_keeps_rank_0_only():
    logprobs = np.log([0.5, 0.3, 0.2])
    batch = make_batch([logprobs.tolist()])

    result = truncate_logprobs_top_p(batch, top_p=0.49)

    expected = np.array([[logprobs[0], -np.inf, -np.inf]])
    np.testing.assert_allclose(result[0][1], expected)


def test_top_p_above_total_topk_mass_keeps_all():
    logprobs = np.log([0.4, 0.3, 0.2])  # top-k mass 0.9 < 0.95
    batch = make_batch([logprobs.tolist()])

    result = truncate_logprobs_top_p(batch, top_p=0.95)

    np.testing.assert_allclose(result[0][1], logprobs.reshape(1, -1))


def test_top_p_token_ids_passed_through_input_untouched():
    batch = make_batch([[-1.0, -2.0, -3.0], [-0.5, -1.5, -2.5]])
    original_ids = batch[0][0].copy()
    original_logprobs = batch[0][1].copy()

    result = truncate_logprobs_top_p(batch, top_p=0.5)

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

    result = truncate_logprobs_top_p(scale_logprobs_temperature(batch, params), params.top_p)

    expected = np.array([[logprobs[0] / 0.5, -np.inf, -np.inf]])
    np.testing.assert_allclose(result[0][1], expected)


## ---------------------------------------------------------
## log_probs_of_tokens
## ---------------------------------------------------------


def test_readout_normalizes_each_row_over_its_own_mass():
    # Row 0 is a full distribution [0.6, 0.4]; row 1 is a truncated footprint
    # [0.3, 0.2] of mass 0.5: each row is scored over its own normalized mass.
    # make_batch ids: row 0 = [0, 1], row 1 = [2, 3].
    batch = make_batch([[np.log(0.6), np.log(0.4)], [np.log(0.3), np.log(0.2)]])

    result = log_probs_of_tokens(batch, [[0, 2]])

    np.testing.assert_allclose(result, [np.log(0.6) + np.log(0.3 / 0.5)])


def test_readout_scores_rank_1_of_a_normalized_row():
    batch = make_batch([[np.log(0.6), np.log(0.4)]])

    result = log_probs_of_tokens(batch, [[1]])

    np.testing.assert_allclose(result, [np.log(0.4)])


def test_readout_start_position_offsets_scoring():
    # With start_positions=1 the token is scored against row 1, the truncated [0.3, 0.2] row.
    batch = make_batch([[np.log(0.6), np.log(0.4)], [np.log(0.3), np.log(0.2)]])

    result = log_probs_of_tokens(batch, [[3]], start_positions=1)

    np.testing.assert_allclose(result, [np.log(0.2 / 0.5)])


def test_readout_per_sequence_start_positions():
    seq1 = (
        np.array([[10, 11], [12, 13]]),
        np.array([[np.log(0.6), np.log(0.4)], [np.log(0.3), np.log(0.2)]]),
    )
    seq2 = (np.array([[14, 15]]), np.array([[np.log(0.5), np.log(0.5)]]))

    result = log_probs_of_tokens([seq1, seq2], [[13], [15]], start_positions=[1, 0])

    np.testing.assert_allclose(result, [np.log(0.2 / 0.5), np.log(0.5)])


def test_readout_absent_token_scores_minus_inf():
    batch = make_batch([[np.log(0.6), np.log(0.4)]])

    result = log_probs_of_tokens(batch, [[99]])

    assert result == [-np.inf]


def test_readout_empty_sequence_scores_zero():
    batch = make_batch([[np.log(0.6), np.log(0.4)]])

    result = log_probs_of_tokens(batch, [[]])

    assert result == [0.0]


def test_readout_temperature_scaled_row():
    # T=0.5 sharpens the row to mass p^2, renormalized over the top-k footprint.
    batch = make_batch([np.log([0.9, 0.07, 0.03]).tolist()])
    scaled = scale_logprobs_temperature(batch, TextSamplingParameters(initial_temp=0.5))

    result = log_probs_of_tokens(scaled, [[0]])

    mass = 0.9**2 + 0.07**2 + 0.03**2
    np.testing.assert_allclose(result, [np.log(0.9**2 / mass)])


def test_readout_top_p_truncated_excluded_token_scores_minus_inf():
    # Nucleus (top_p=0.6) keeps ranks 0-1; rank 2 is excluded and scores -inf,
    # while rank 1 is renormalized over the nucleus mass 0.8.
    batch = make_batch([np.log([0.5, 0.3, 0.2]).tolist()])
    truncated = truncate_logprobs_top_p(batch, top_p=0.6)

    np.testing.assert_allclose(log_probs_of_tokens(truncated, [[2]]), [-np.inf])
    np.testing.assert_allclose(log_probs_of_tokens(truncated, [[1]]), [np.log(0.3 / 0.8)])


def test_readout_input_untouched():
    batch = make_batch([[np.log(0.6), np.log(0.4)], [np.log(0.3), np.log(0.2)]])
    original_ids = batch[0][0].copy()
    original_logprobs = batch[0][1].copy()

    log_probs_of_tokens(batch, [[0, 2]])

    np.testing.assert_array_equal(batch[0][0], original_ids)
    np.testing.assert_array_equal(batch[0][1], original_logprobs)


def test_readout_count_mismatch_raises():
    batch = make_batch([[np.log(0.6), np.log(0.4)]])

    with pytest.raises(ValueError, match="one token sequence per sequence"):
        log_probs_of_tokens(batch, [[0], [1]])


def test_readout_extending_past_signal_raises():
    batch = make_batch([[np.log(0.6), np.log(0.4)]])

    with pytest.raises(ValueError, match="extends past"):
        log_probs_of_tokens(batch, [[0, 1]])


def test_readout_negative_start_raises():
    batch = make_batch([[np.log(0.6), np.log(0.4)]])

    with pytest.raises(ValueError, match="non-negative"):
        log_probs_of_tokens(batch, [[0]], start_positions=-1)


def test_readout_start_positions_length_mismatch_raises():
    batch = make_batch([[np.log(0.6), np.log(0.4)]])

    with pytest.raises(ValueError, match="one start position per sequence"):
        log_probs_of_tokens(batch, [[0]], start_positions=[0, 1])


def test_readout_numpy_integer_start_accepted():
    batch = make_batch([[np.log(0.6), np.log(0.4)], [np.log(0.3), np.log(0.2)]])

    result = log_probs_of_tokens(batch, [[3]], start_positions=np.int64(1))

    np.testing.assert_allclose(result, [np.log(0.2 / 0.5)])


def test_readout_float_start_rejected():
    batch = make_batch([[np.log(0.6), np.log(0.4)], [np.log(0.3), np.log(0.2)]])

    with pytest.raises(ValueError, match="integers"):
        log_probs_of_tokens(batch, [[3]], start_positions=[1.5])  # type: ignore[reportArgumentType]


def test_readout_non_integer_token_rejected():
    batch = make_batch([[np.log(0.6), np.log(0.4)]])

    with pytest.raises(ValueError, match="integers"):
        log_probs_of_tokens(batch, [[0.5]])  # type: ignore[reportArgumentType]


def test_readout_zero_dimensional_token_rejected():
    batch = make_batch([[np.log(0.6), np.log(0.4)]])

    with pytest.raises(ValueError, match="one-dimensional"):
        log_probs_of_tokens(batch, [np.asarray(7)])  # type: ignore[reportArgumentType]
