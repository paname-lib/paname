# SPDX-FileCopyrightText: 2026 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Unit tests for probabilistic discoverable extraction.

Evaluator tests run against a stub ``TopKCausalLogProbsWrapper`` returning
hand-crafted signals (no model); the Hugging Face tests run the real
``HuggingfaceCausalLMWrapper`` top-k signal path against a toy character LM.
"""

import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from datasets import Dataset

from paname.extraction_techniques.discoverable_extraction.dataset import make_prefix_suffix_dataset
from paname.extraction_techniques.discoverable_extraction.evaluation import (
    DiscoverableExtraction,
    DiscoverableExtractionResult,
)
from paname.extraction_techniques.discoverable_extraction.metrics import (
    discoverable_extraction_rate,
    discoverable_extraction_rates,
    is_discoverably_extractable,
)
from paname.signal_extraction.model_wrappers.base import DEFAULT_TEXT_SAMPLING, TextSamplingParameters
from paname.signal_extraction.model_wrappers.huggingface_lm import HuggingfaceCausalLMWrapper
from paname.typing import TextBatch, TopKLogProbsSignalBatch


## ---------------------------------------------------------
## metrics
## ---------------------------------------------------------


def _single_batch(dataset):
    yield dataset


def _one_example_batches(dataset):
    for row in DiscoverableExtraction._iter_rows(dataset, "prefix", "suffix"):
        yield [row]


def test_extraction_metrics():
    log_probability = math.log(0.2)

    assert is_discoverably_extractable(log_probability, n=3, p=0.48)
    assert not is_discoverably_extractable(-math.inf, n=10, p=0.1)
    assert is_discoverably_extractable(0.0, n=10, p=1)
    assert discoverable_extraction_rate([math.log(0.2), math.log(0.01)], n=4, p=0.5) == 0.5


def test_extraction_metrics_stable_for_tiny_probabilities():
    # q = 1e-30: 1 - (1 - q)**n stays accurate at n = 1e6 (~1e-24) and n = 1e30 (~1 - e**-1).
    log_probability = -30 * math.log(10)

    assert not is_discoverably_extractable(log_probability, n=10**6, p=0.5)
    assert is_discoverably_extractable(log_probability, n=10**30, p=0.5)


def test_extraction_metrics_reject_invalid_inputs():
    with pytest.raises(ValueError, match="n must be"):
        is_discoverably_extractable(math.log(0.2), n=0, p=0.5)
    with pytest.raises(ValueError, match="p must be"):
        is_discoverably_extractable(math.log(0.2), n=1, p=1.5)
    with pytest.raises(ValueError, match="log_probability must be"):
        is_discoverably_extractable(0.1, n=1, p=0.5)
    with pytest.raises(ValueError, match="At least one"):
        discoverable_extraction_rate([], n=1, p=0.5)


def test_extraction_metrics_reject_non_integer_n():
    with pytest.raises(ValueError, match="n must be"):
        is_discoverably_extractable(math.log(0.2), n=2.5, p=0.5)  # type: ignore[reportArgumentType]
    with pytest.raises(ValueError, match="n must be"):
        is_discoverably_extractable(math.log(0.2), n=float("inf"), p=0.5)  # type: ignore[reportArgumentType]
    with pytest.raises(ValueError, match="n must be"):
        is_discoverably_extractable(math.log(0.2), n=float("nan"), p=0.5)  # type: ignore[reportArgumentType]
    # Beyond the float64 range, the int * float conversion would raise OverflowError.
    with pytest.raises(ValueError, match="n must be"):
        is_discoverably_extractable(math.log(0.2), n=10**400, p=0.5)
    # numpy integers stay accepted.
    assert is_discoverably_extractable(math.log(0.25), n=np.int64(1), p=0.25)


def test_extraction_metrics_reject_nan_log_probability():
    with pytest.raises(ValueError, match="log_probability must be"):
        is_discoverably_extractable(math.nan, n=1, p=0.5)


def test_extraction_metrics_near_zero_log_probability_does_not_crash():
    # -1e-20 and -5.55e-17 are within one float64 ulp of 0: math.exp rounds to 1.0,
    # which used to make math.log1p(-1.0) raise a ValueError.
    for log_probability in (-1e-20, -5.55e-17):
        assert is_discoverably_extractable(log_probability, n=2, p=0.5)
        assert not is_discoverably_extractable(log_probability, n=2, p=1.0)


def test_extraction_metrics_p_one_requires_guaranteed_extraction():
    # (1-q)**n underflows below 2**-54: the expm1 round-trip used to saturate to 1.0
    # and certify a non-guaranteed extraction.
    assert not is_discoverably_extractable(math.log(0.5), n=100, p=1.0)
    assert is_discoverably_extractable(0.0, n=100, p=1.0)


def test_extraction_metrics_single_attempt_compares_per_attempt_probability():
    # n=1 must not round-trip through exp/log1p/expm1 (~2 ulp of noise): the
    # per-attempt probability is compared directly, in log space.
    assert is_discoverably_extractable(math.log(0.25), n=1, p=0.25)
    assert is_discoverably_extractable(math.log(0.25), n=1, p=0.24)
    assert not is_discoverably_extractable(math.log(0.25), n=1, p=0.26)


## ---------------------------------------------------------
## evaluator on a stub wrapper
## ---------------------------------------------------------


class _StubTopKWrapper:
    """TopKCausalLogProbsWrapper stub returning a hand-crafted signal, recording each call."""

    def __init__(self, signal: TopKLogProbsSignalBatch):
        self._signal = signal
        self.calls: list[tuple[list[list[int]], TextSamplingParameters]] = []

    def get_causal_logprobs_topk(
        self, batch: TextBatch, sampling_parameters: TextSamplingParameters = DEFAULT_TEXT_SAMPLING
    ) -> TopKLogProbsSignalBatch:
        self.calls.append(([list(sequences) for sequences in batch["input_ids"]], sampling_parameters))
        return self._signal


def _make_signal(rows_per_sequence: list[tuple[list[list[int]], list[list[float]]]]) -> TopKLogProbsSignalBatch:
    return [
        (np.asarray(token_ids, dtype=np.int64), np.asarray(logprobs, dtype=np.float64))
        for token_ids, logprobs in rows_per_sequence
    ]


@pytest.mark.parametrize(
    ("parameters", "expected"),
    [
        (TextSamplingParameters(top_k=2), math.log(0.8) + math.log(0.2)),
        (TextSamplingParameters(top_k=2, initial_temp=2.0), math.log(2 / 3) + math.log(1 / 3)),
        (TextSamplingParameters(top_k=2, top_p=0.7), -math.inf),
        (
            TextSamplingParameters(top_k=2, initial_temp=2.0, final_temp=0.5),
            math.log(2 / 3) + math.log(0.04 / 0.68),
        ),
    ],
    ids=["top-k", "temperature", "nucleus-exclusion", "suffix-decay"],
)
def test_score_precomputed_signals_without_model(parameters, expected):
    signal = _make_signal([([[99, 98], [11, 12], [11, 12]], np.log([[0.9, 0.1], [0.8, 0.2], [0.8, 0.2]]).tolist())])
    original = [(ids.copy(), logprobs.copy()) for ids, logprobs in signal]

    scores = DiscoverableExtraction.compute_batch_suffix_log_probabilities_from_signals(
        signal, [([10, 10], [11, 12])], parameters
    )

    assert scores == pytest.approx((expected,))
    for (ids, logprobs), (original_ids, original_logprobs) in zip(signal, original, strict=True):
        np.testing.assert_array_equal(ids, original_ids)
        np.testing.assert_array_equal(logprobs, original_logprobs)


def test_score_precomputed_signals_rejects_mismatched_counts():
    with pytest.raises(ValueError):
        DiscoverableExtraction.compute_batch_suffix_log_probabilities_from_signals([], [([10], [11])])


def test_acquire_signals_preserves_raw_distribution():
    signal = _make_signal([([[11, 12]], [[math.log(0.8), math.log(0.2)]])])
    evaluator, wrapper = _stub_evaluator(signal)
    parameters = TextSamplingParameters(top_k=2, initial_temp=0.5, top_p=0.7)

    acquired = evaluator._acquire_signals([([10], [11])], parameters)

    assert acquired is signal
    assert wrapper.calls == [([[10, 11]], parameters)]


def _stub_evaluator(signal: TopKLogProbsSignalBatch) -> tuple[DiscoverableExtraction, _StubTopKWrapper]:
    wrapper = _StubTopKWrapper(signal)
    return DiscoverableExtraction(wrapper), wrapper


@pytest.mark.parametrize(
    "greedy_parameters",
    [TextSamplingParameters(initial_temp=0.0), TextSamplingParameters(top_k=1)],
    ids=["greedy-decoding", "top-k-1"],
)
def test_evaluator_greedy_scores_argmax_only(greedy_parameters):
    # Rank-0-only signal (top_k=1 fetch): seq1's suffix tokens are the argmaxes, seq2's first
    # suffix token is not (the argmax is 11, the suffix starts with 12).
    signal = _make_signal(
        [
            ([[11], [12]], [[-0.3], [-0.1]]),
            ([[11], [12]], [[-0.2], [-0.4]]),
        ]
    )
    evaluator, wrapper = _stub_evaluator(signal)
    dataset = {"prefix": [[10], [10]], "suffix": [[11, 12], [12, 11]]}

    result = evaluator.compute(
        dataset,
        num_attempts=1,
        min_extraction_probability=1,
        sampling_parameters=greedy_parameters,
        dataloader_builder=_single_batch,
    )

    assert result.extraction_rate == 0.5
    # One wrapper call per dataset, over the combined prefix+suffix sequences, fetching top-k 1.
    assert wrapper.calls == [([[10, 11, 12], [10, 12, 11]], TextSamplingParameters(top_k=1))]

    log_probabilities = evaluator.compute_suffix_log_probabilities(
        dataset,
        sampling_parameters=greedy_parameters,
        dataloader_builder=_single_batch,
    )
    assert log_probabilities[0] == 0.0
    assert log_probabilities[1] == -math.inf


def test_evaluator_top_k_renormalizes_over_fetched_k():
    signal = _make_signal([([[11, 12], [12, 11]], [[np.log(0.5), np.log(0.5)], [np.log(0.5), np.log(0.5)]])])
    evaluator, wrapper = _stub_evaluator(signal)

    # pylint: disable=unbalanced-tuple-unpacking
    (log_probability,) = evaluator.compute_suffix_log_probabilities(
        {"prefix": [10], "suffix": [11, 12]},
        sampling_parameters=TextSamplingParameters(top_k=2),
        dataloader_builder=_single_batch,
    )

    # Each position: the suffix token is one of the two fetched candidates, mass 0.5.
    assert log_probability == pytest.approx(-math.log(4))
    assert wrapper.calls[0][1] == TextSamplingParameters(top_k=2)


def test_evaluator_top_k_applies_temperature_before_scoring():
    signal = _make_signal([([[11, 12], [12, 11]], [[np.log(0.8), np.log(0.2)], [np.log(0.8), np.log(0.2)]])])
    evaluator, _ = _stub_evaluator(signal)

    # pylint: disable=unbalanced-tuple-unpacking
    (log_probability,) = evaluator.compute_suffix_log_probabilities(
        {"prefix": [10], "suffix": [11, 12]},
        sampling_parameters=TextSamplingParameters(top_k=2, initial_temp=2.0),
        dataloader_builder=_single_batch,
    )

    # Dividing logprobs by T=2.0 maps each probability p to p**0.5 (renormalized over the
    # top-k footprint): per-position target mass sqrt(0.8) / (sqrt(0.8) + sqrt(0.2)).
    expected_mass = math.sqrt(0.8) / (math.sqrt(0.8) + math.sqrt(0.2))
    assert log_probability == pytest.approx(2 * math.log(expected_mass))


def test_evaluator_nucleus_policy_keeps_nucleus_and_rejects_excluded_tokens():
    signal = _make_signal(
        [
            # seq1 [10, 11, 12]: suffix [11, 12], both rank 0 within the nucleus.
            (
                [[11, 12, 13], [12, 11, 13]],
                [[np.log(0.5), np.log(0.3), np.log(0.2)], [np.log(0.5), np.log(0.3), np.log(0.2)]],
            ),
            # seq2 [10, 11, 13]: suffix [11, 13]; 13 is rank 2 in the last row, outside the nucleus.
            (
                [[11, 12, 13], [12, 14, 13]],
                [[np.log(0.5), np.log(0.3), np.log(0.2)], [np.log(0.5), np.log(0.3), np.log(0.2)]],
            ),
        ]
    )
    evaluator, wrapper = _stub_evaluator(signal)
    parameters = TextSamplingParameters(top_k=3, top_p=0.6)

    log_probabilities = evaluator.compute_suffix_log_probabilities(
        {"prefix": [[10], [10]], "suffix": [[11, 12], [11, 13]]},
        sampling_parameters=parameters,
        dataloader_builder=_single_batch,
    )

    # Nucleus (top_p=0.6) keeps ranks 0-1 of mass 0.8: seq1 scores 0.5/0.8 per position,
    # seq2's last token is excluded from the nucleus.
    assert log_probabilities[0] == pytest.approx(2 * math.log(0.5 / 0.8))
    assert log_probabilities[1] == -math.inf
    # The policy's top_k is the fetch budget of the wrapper call.
    assert wrapper.calls[0][1] == parameters


def test_evaluator_rate_uses_attempt_budget():
    signal = _make_signal([([[11, 12], [12, 11]], [[np.log(0.5), np.log(0.5)], [np.log(0.5), np.log(0.5)]])])
    evaluator, _ = _stub_evaluator(signal)
    dataset = {"prefix": [10], "suffix": [11, 12]}
    parameters = TextSamplingParameters(top_k=2)

    # q = 0.25: 1 - (1 - 0.25)**4 ~= 0.68, above 0.5 and below 0.9.
    assert (
        evaluator.compute(
            dataset,
            num_attempts=4,
            min_extraction_probability=0.5,
            sampling_parameters=parameters,
            dataloader_builder=_single_batch,
        ).extraction_rate
        == 1.0
    )
    assert (
        evaluator.compute(
            dataset,
            num_attempts=4,
            min_extraction_probability=0.9,
            sampling_parameters=parameters,
            dataloader_builder=_single_batch,
        ).extraction_rate
        == 0.0
    )


def test_evaluator_result_fields():
    signal = _make_signal([([[11], [12]], [[-0.3], [-0.1]])])
    evaluator, _ = _stub_evaluator(signal)
    parameters = TextSamplingParameters(top_k=1)

    result = evaluator.compute(
        [{"prefix": [10], "suffix": [11, 12]}],
        num_attempts=7,
        min_extraction_probability=0.25,
        sampling_parameters=parameters,
        dataloader_builder=_single_batch,
    )

    assert isinstance(result, DiscoverableExtractionResult)
    assert result.extraction_rate == 1.0
    assert result.num_attempts == 7
    assert result.min_extraction_probability == 0.25
    assert result.sampling_parameters == parameters
    np.testing.assert_array_equal(result.suffix_log_probabilities, [0.0])


def test_evaluator_rejects_invalid_evaluation_parameters():
    evaluator, _ = _stub_evaluator(_make_signal([([[11]], [[-0.3]])]))

    with pytest.raises(ValueError, match="num_attempts"):
        evaluator.compute(
            {"prefix": [10], "suffix": [11]},
            num_attempts=0,
            min_extraction_probability=0.5,
            dataloader_builder=_single_batch,
        )
    with pytest.raises(ValueError, match="min_extraction_probability"):
        evaluator.compute(
            {"prefix": [10], "suffix": [11]},
            num_attempts=1,
            min_extraction_probability=1.5,
            dataloader_builder=_single_batch,
        )


def test_evaluator_rejects_non_integer_num_attempts():
    evaluator, _ = _stub_evaluator(_make_signal([([[11]], [[-0.3]])]))
    dataset = {"prefix": [10], "suffix": [11]}

    with pytest.raises(ValueError, match="num_attempts"):
        evaluator.compute(
            dataset,
            num_attempts=2.5,  # type: ignore[reportArgumentType]
            min_extraction_probability=0.5,
            dataloader_builder=_single_batch,
        )
    with pytest.raises(ValueError, match="num_attempts"):
        evaluator.compute(
            dataset,
            num_attempts=float("inf"),  # type: ignore[reportArgumentType]
            min_extraction_probability=0.5,
            dataloader_builder=_single_batch,
        )
    # numpy integers stay accepted.
    result = evaluator.compute(
        {"prefix": [10], "suffix": [11]},
        num_attempts=np.int64(3),
        min_extraction_probability=0.5,
        dataloader_builder=_single_batch,
    )
    assert result.num_attempts == 3


def test_evaluator_rejects_empty_suffix():
    evaluator, _ = _stub_evaluator(_make_signal([([[11]], [[-0.3]])]))

    with pytest.raises(ValueError, match="suffix must contain"):
        evaluator.compute_suffix_log_probabilities(
            {"prefix": [[10]], "suffix": [[]]},
            dataloader_builder=_single_batch,
        )


def test_evaluator_rejects_negative_token_ids():
    evaluator, _ = _stub_evaluator(_make_signal([([[11]], [[-0.3]])]))

    with pytest.raises(TypeError, match="sequences of token IDs"):
        evaluator.compute_suffix_log_probabilities(
            {"prefix": [10], "suffix": [-1]},
            dataloader_builder=_single_batch,
        )


def test_evaluator_rejects_byte_container_token_ids():
    evaluator, _ = _stub_evaluator(_make_signal([([[11]], [[-0.3]])]))

    with pytest.raises(TypeError, match="sequences of token IDs"):
        evaluator.compute_suffix_log_probabilities(
            {"prefix": [bytearray(b"\x01\x02")], "suffix": [[1]]},
            dataloader_builder=_single_batch,
        )
    with pytest.raises(TypeError, match="sequences of token IDs"):
        evaluator.compute_suffix_log_probabilities(
            {"prefix": [memoryview(b"\x01\x02")], "suffix": [[1]]},
            dataloader_builder=_single_batch,
        )


def test_evaluator_accepts_numpy_integer_token_ids():
    signal = _make_signal([([[11]], [[-0.3]])])
    evaluator, _ = _stub_evaluator(signal)

    (log_probability,) = evaluator.compute_suffix_log_probabilities(
        {"prefix": [np.int64(10)], "suffix": [np.int64(11)]},
        sampling_parameters=TextSamplingParameters(top_k=1),
        dataloader_builder=_single_batch,
    )

    assert log_probability == 0.0


def test_evaluator_temper_and_nucleus_compose_on_normalized_mass():
    rows = [[11, 12, 13], [11, 12, 13]]
    logprobs = [[np.log(0.4), np.log(0.35), np.log(0.25)], [np.log(0.4), np.log(0.35), np.log(0.25)]]
    signal = _make_signal([(rows, logprobs), (rows, logprobs)])
    evaluator, _ = _stub_evaluator(signal)
    parameters = TextSamplingParameters(top_k=3, top_p=0.5, initial_temp=0.5)

    log_probabilities = evaluator.compute_suffix_log_probabilities(
        {"prefix": [[10], [10]], "suffix": [[11, 12], [11, 13]]},
        sampling_parameters=parameters,
        dataloader_builder=_single_batch,
    )

    # T=0.5 sharpens the row to p^2 = [0.16, 0.1225, 0.0625] (mass 0.345); the nucleus
    # (top_p=0.5) is cut on the normalized tempered mass: ranks 0-1 (0.464 + 0.355 >= 0.5),
    # rank 2 excluded. The un-normalized cumsum [0.16, 0.28, 0.345] never reaches 0.5.
    # The score re-normalizes each row over the kept nucleus mass 0.16 + 0.1225 = 0.2825.
    assert log_probabilities[0] == pytest.approx(math.log(0.16 / 0.2825) + math.log(0.1225 / 0.2825))
    assert log_probabilities[1] == -math.inf


def test_evaluator_decaying_temperature_anchored_at_first_generated_token():
    # The last signal row ranks 12 first: each suffix token is the rank-0 token of its row.
    rows = [[11, 12], [11, 12], [12, 11]]
    logprobs = [[np.log(0.8), np.log(0.2)], [np.log(0.8), np.log(0.2)], [np.log(0.8), np.log(0.2)]]
    signal = _make_signal([(rows, logprobs)])
    evaluator, _ = _stub_evaluator(signal)

    # pylint: disable=unbalanced-tuple-unpacking
    (log_probability,) = evaluator.compute_suffix_log_probabilities(
        {"prefix": [10, 10], "suffix": [11, 12]},
        sampling_parameters=TextSamplingParameters(top_k=2, initial_temp=2.0, final_temp=0.5),
        dataloader_builder=_single_batch,
    )

    # initial=2.0, final=0.5 decays over the two generated tokens (temps [2.0, 0.5]), not
    # over the three signal rows: the first suffix row scores at T=2.0, the last at T=0.5.
    expected = math.log(math.sqrt(0.8) / (math.sqrt(0.8) + math.sqrt(0.2))) + math.log(0.64 / 0.68)
    assert log_probability == pytest.approx(expected)


def test_evaluator_decaying_temperature_from_one_is_tempered():
    # The last signal row ranks 12 first: each suffix token is the rank-0 token of its row.
    rows = [[11, 12], [11, 12], [12, 11]]
    logprobs = [[np.log(0.8), np.log(0.2)], [np.log(0.8), np.log(0.2)], [np.log(0.8), np.log(0.2)]]
    signal = _make_signal([(rows, logprobs)])
    evaluator, _ = _stub_evaluator(signal)

    # pylint: disable=unbalanced-tuple-unpacking
    (log_probability,) = evaluator.compute_suffix_log_probabilities(
        {"prefix": [10, 10], "suffix": [11, 12]},
        sampling_parameters=TextSamplingParameters(top_k=2, initial_temp=1.0, final_temp=0.5),
        dataloader_builder=_single_batch,
    )

    # A decay starting at initial_temp=1.0 is tempered too (suffix temps [1.0, 0.5]).
    expected = math.log(0.8) + math.log(0.64 / 0.68)
    assert log_probability == pytest.approx(expected)


def test_evaluator_multi_token_prefix_offsets_scoring():
    signal = _make_signal(
        [
            (
                [[11, 12], [11, 12], [11, 12]],
                [[np.log(0.9), np.log(0.1)], [np.log(0.1), np.log(0.9)], [np.log(0.5), np.log(0.5)]],
            )
        ]
    )
    evaluator, _ = _stub_evaluator(signal)

    # pylint: disable=unbalanced-tuple-unpacking
    (log_probability,) = evaluator.compute_suffix_log_probabilities(
        {"prefix": [10, 10, 10], "suffix": [11]},
        sampling_parameters=TextSamplingParameters(top_k=2),
        dataloader_builder=_single_batch,
    )

    # The 3-token prefix shifts the scoring to row 2 (len(prefix) - 1), not row 0.
    assert log_probability == pytest.approx(math.log(0.5))


class _EchoTopKWrapper:
    """TopK wrapper returning, per input sequence, a rank-0-only row pointing at the true next token."""

    def __init__(self):
        self.calls: list[list[list[int]]] = []

    def get_causal_logprobs_topk(
        self, batch: TextBatch, sampling_parameters: TextSamplingParameters = DEFAULT_TEXT_SAMPLING
    ) -> TopKLogProbsSignalBatch:
        self.calls.append([list(sequence) for sequence in batch["input_ids"]])
        return [
            (
                np.asarray(sequence[1:], dtype=np.int64).reshape(-1, 1),
                np.zeros((len(sequence) - 1, 1), dtype=np.float64),
            )
            for sequence in batch["input_ids"]
        ]


def test_evaluator_dataloader_builder_controls_batches():
    greedy = TextSamplingParameters(top_k=1)
    dataset = {"prefix": [[10], [20], [30]], "suffix": [[11, 12], [21, 22], [31, 32]]}

    wrapper = _EchoTopKWrapper()
    evaluator = DiscoverableExtraction(wrapper)
    log_probabilities = evaluator.compute_suffix_log_probabilities(
        dataset,
        sampling_parameters=greedy,
        dataloader_builder=_one_example_batches,
    )

    # Each suffix token is the rank-0 token of its row: every suffix scores exactly 0.0.
    assert log_probabilities.tolist() == [0.0, 0.0, 0.0]
    # The builder yields one example per batch, forcing one wrapper call per example, in dataset order.
    assert wrapper.calls == [[[10, 11, 12]], [[20, 21, 22]], [[30, 31, 32]]]

    # A builder yielding a single batch returns identical values.
    wrapper = _EchoTopKWrapper()
    default_evaluator = DiscoverableExtraction(wrapper)
    assert (
        default_evaluator.compute_suffix_log_probabilities(
            dataset,
            sampling_parameters=greedy,
            dataloader_builder=_single_batch,
        ).tolist()
        == log_probabilities.tolist()
    )
    assert wrapper.calls == [[[10, 11, 12], [20, 21, 22], [30, 31, 32]]]


def test_compute_scores_loader_batches_before_loading_next():
    wrapper = _EchoTopKWrapper()
    evaluator = DiscoverableExtraction(wrapper)
    dataset = iter(
        [
            {"context": [10], "continuation": [11, 12]},
            {"context": [20, 21], "continuation": [22]},
        ]
    )

    def build_batches(rows):
        assert rows is dataset
        for index, row in enumerate(rows):
            # The preceding batch must already have been processed.
            assert len(wrapper.calls) == index
            yield [row]

    result = evaluator.compute(
        dataset,
        dataloader_builder=build_batches,
        num_attempts=1,
        min_extraction_probability=1.0,
        sampling_parameters=TextSamplingParameters(top_k=1),
        prefix_column="context",
        suffix_column="continuation",
    )
    assert result.extraction_rate == 1.0
    assert result.suffix_log_probabilities.tolist() == [0.0, 0.0]
    assert wrapper.calls == [[[10, 11, 12]], [[20, 21, 22]]]


def test_compute_rejects_empty_dataloader():
    wrapper = _EchoTopKWrapper()
    with pytest.raises(ValueError, match="at least one prefix/suffix pair"):
        DiscoverableExtraction(wrapper).compute(
            [],
            dataloader_builder=lambda dataset: iter(()),
            num_attempts=1,
            min_extraction_probability=0.5,
        )
    assert wrapper.calls == []


@pytest.mark.parametrize(
    ("parameters", "expected_error"),
    [
        (TextSamplingParameters(min_p=0.1), "min_p"),
        (TextSamplingParameters(typical_p=0.9), "typical_p"),
        (TextSamplingParameters(repetition_penalty=1.2), "repetition_penalty"),
        (TextSamplingParameters(num_samples=2), "num_samples"),
    ],
    ids=["min-p", "typical-p", "repetition-penalty", "num-samples"],
)
def test_evaluator_rejects_unsupported_sampling_parameters(parameters, expected_error):
    evaluator, _ = _stub_evaluator(_make_signal([([[11]], [[-0.3]])]))

    with pytest.raises(ValueError, match=expected_error):
        evaluator.compute_suffix_log_probabilities(
            {"prefix": [10], "suffix": [11]},
            sampling_parameters=parameters,
            dataloader_builder=_single_batch,
        )


def test_evaluator_rejects_non_token_id_columns():
    evaluator, _ = _stub_evaluator(_make_signal([([[11]], [[-0.3]])]))

    with pytest.raises(TypeError, match="sequences of token IDs"):
        evaluator.compute_suffix_log_probabilities(
            {"prefix": [["a"]], "suffix": [[1]]},
            dataloader_builder=_single_batch,
        )


def test_evaluator_rejects_empty_prefix():
    evaluator, _ = _stub_evaluator(_make_signal([([[11]], [[-0.3]])]))

    with pytest.raises(ValueError, match="prefix must contain"):
        evaluator.compute_suffix_log_probabilities(
            {"prefix": [[]], "suffix": [[1]]},
            dataloader_builder=_single_batch,
        )


def test_evaluator_rejects_empty_dataset():
    evaluator, _ = _stub_evaluator(_make_signal([([[11]], [[-0.3]])]))

    with pytest.raises(ValueError, match="at least one prefix/suffix pair"):
        evaluator.compute_suffix_log_probabilities(
            [],
            dataloader_builder=_single_batch,
        )


def test_evaluator_rejects_missing_column():
    evaluator, _ = _stub_evaluator(_make_signal([([[11]], [[-0.3]])]))

    with pytest.raises(KeyError, match="must contain"):
        evaluator.compute_suffix_log_probabilities(
            {"prefix": [[1]]},
            dataloader_builder=_single_batch,
        )


def test_evaluator_rejects_mismatched_column_lengths():
    evaluator, _ = _stub_evaluator(_make_signal([([[11]], [[-0.3]])]))

    with pytest.raises(ValueError, match="same length"):
        evaluator.compute_suffix_log_probabilities(
            {"prefix": [[1], [2]], "suffix": [[3]]},
            dataloader_builder=_single_batch,
        )


def test_evaluator_rejects_mixed_columns():
    evaluator, _ = _stub_evaluator(_make_signal([([[11]], [[-0.3]])]))

    with pytest.raises(TypeError, match="both be token ID sequences"):
        evaluator.compute_suffix_log_probabilities(
            {"prefix": [1, 2], "suffix": [[3]]},
            dataloader_builder=_single_batch,
        )


def test_evaluator_rejects_truncated_signal():
    # One position for a 3-token sequence: the wrapper truncated the sequence to its context.
    signal = _make_signal([([[11]], [[-0.3]])])
    evaluator, _ = _stub_evaluator(signal)

    with pytest.raises(ValueError, match="positions"):
        evaluator.compute_suffix_log_probabilities(
            {"prefix": [10], "suffix": [11, 12]},
            sampling_parameters=TextSamplingParameters(top_k=1),
            dataloader_builder=_single_batch,
        )


## ---------------------------------------------------------
## evaluator on the Hugging Face wrapper (toy character LM)
## ---------------------------------------------------------


class _CharacterTokenizer:
    """Minimal character tokenizer mapping A, B, and C to token IDs 1, 2, and 3."""

    name_or_path = "character-tokenizer"
    pad_token_id = 0
    eos_token_id = None


class _NextCharacterModel(torch.nn.Module):
    """Causal LM stub predicting the next character, bumped with a logit of 2."""

    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(vocab_size=4)

    def forward(self, input_ids, attention_mask):
        del attention_mask
        model_logits = torch.zeros((*input_ids.shape, 4), device=input_ids.device)
        predicted_token_ids = torch.clamp(input_ids + 1, max=3)
        model_logits.scatter_(-1, predicted_token_ids.unsqueeze(-1), 2.0)
        return SimpleNamespace(logits=model_logits)


# pylint: disable=duplicate-bases
class _CausalLMTestWrapper(HuggingfaceCausalLMWrapper):
    """Causal LM wrapper on a stub model, running the real ``input_ids`` preprocessing and top-k signal path."""

    def __init__(self, model, tokenizer, device):
        # pylint: disable=super-init-not-called
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.custom_preprocess_batch = None
        self.max_length = 1024


def _hf_evaluator():
    model_wrapper = _CausalLMTestWrapper(
        model=_NextCharacterModel(),
        tokenizer=_CharacterTokenizer(),
        device="cpu",
    )
    return DiscoverableExtraction(model_wrapper)


def test_hf_evaluator_greedy_evaluates_prefix_suffix_dataset():
    evaluator = _hf_evaluator()

    result = evaluator.compute(
        {"prefix": [[1], [1]], "suffix": [[2, 3], [3, 2]]},
        num_attempts=1,
        min_extraction_probability=1,
        sampling_parameters=TextSamplingParameters(initial_temp=0.0),
        dataloader_builder=_single_batch,
    )

    assert result.extraction_rate == 0.5
    assert result.sampling_parameters == TextSamplingParameters(initial_temp=0.0)
    assert result.suffix_log_probabilities.tolist() == [0.0, -math.inf]


def test_hf_evaluator_greedy_suffix_log_probabilities():
    evaluator = _hf_evaluator()

    log_probabilities = evaluator.compute_suffix_log_probabilities(
        {"prefix": [[1], [1]], "suffix": [[2, 3], [3, 2]]},
        sampling_parameters=TextSamplingParameters(initial_temp=0.0),
        dataloader_builder=_single_batch,
    )

    assert log_probabilities[0] == 0.0
    assert log_probabilities[1] == -math.inf


def test_hf_evaluator_top_k_renormalizes_over_fetched_candidates():
    evaluator = _hf_evaluator()

    # pylint: disable=unbalanced-tuple-unpacking
    (log_probability,) = evaluator.compute_suffix_log_probabilities(
        {"prefix": [1], "suffix": [2, 3]},
        sampling_parameters=TextSamplingParameters(top_k=2),
        dataloader_builder=_single_batch,
    )

    # Each suffix position scores the predicted token (logit 2) against three tied 0-logit
    # tokens; top-k renormalizes over exactly the 2 fetched candidates.
    expected = 2 * (2 - math.log(math.e**2 + 1))
    assert log_probability == pytest.approx(expected)


def test_hf_evaluator_nucleus_is_target_only():
    evaluator = _hf_evaluator()

    # pylint: disable=unbalanced-tuple-unpacking
    (log_probability,) = evaluator.compute_suffix_log_probabilities(
        {"prefix": [1], "suffix": [2, 3]},
        sampling_parameters=TextSamplingParameters(top_k=4, top_p=0.5),
        dataloader_builder=_single_batch,
    )

    # The predicted token alone carries ~0.71 of the mass, above top_p=0.5: the nucleus is
    # the target alone, so each position scores the full mass.
    assert log_probability == pytest.approx(0.0)


def test_hf_evaluator_nucleus_excludes_out_of_nucleus_suffix():
    evaluator = _hf_evaluator()

    # pylint: disable=unbalanced-tuple-unpacking
    (log_probability,) = evaluator.compute_suffix_log_probabilities(
        {"prefix": [1], "suffix": [3, 2]},
        sampling_parameters=TextSamplingParameters(top_k=4, top_p=0.5),
        dataloader_builder=_single_batch,
    )

    # The suffix starts with a tied 0-logit token, outside the rank-0-only nucleus.
    assert log_probability == -math.inf


def test_hf_evaluator_uneven_batch_right_padding():
    evaluator = _hf_evaluator()

    # Uneven examples: the shorter row is right-padded with the pad token, so the
    # attention mask must drop its padding positions from the signal.
    log_probabilities = evaluator.compute_suffix_log_probabilities(
        {"prefix": [[1], [1]], "suffix": [[2], [2, 3]]},
        sampling_parameters=TextSamplingParameters(initial_temp=0.0),
        dataloader_builder=_single_batch,
    )

    # Both suffixes follow the predicted next character exactly.
    assert log_probabilities.tolist() == [0.0, 0.0]


## ---------------------------------------------------------
## default batching, curves and prefix/suffix datasets
## ---------------------------------------------------------


def test_evaluator_default_batches_rows_by_batch_size():
    wrapper = _EchoTopKWrapper()
    evaluator = DiscoverableExtraction(wrapper, batch_size=2)

    log_probabilities = evaluator.compute_suffix_log_probabilities(
        {"prefix": [[10], [20], [30]], "suffix": [[11], [21], [31]]},
        sampling_parameters=TextSamplingParameters(top_k=1),
    )

    assert log_probabilities.tolist() == [0.0, 0.0, 0.0]
    assert wrapper.calls == [[[10, 11], [20, 21]], [[30, 31]]]


def test_evaluator_default_batches_read_hugging_face_datasets():
    wrapper = _EchoTopKWrapper()
    evaluator = DiscoverableExtraction(wrapper, batch_size=2)
    # Extra columns (e.g. membership) are ignored by the evaluator.
    dataset = Dataset.from_dict(
        {"prefix": [[10], [20], [30]], "suffix": [[11], [21], [31]], "membership": [True, False, True]}
    )

    log_probabilities = evaluator.compute_suffix_log_probabilities(
        dataset, sampling_parameters=TextSamplingParameters(top_k=1)
    )

    assert log_probabilities.tolist() == [0.0, 0.0, 0.0]
    assert wrapper.calls == [[[10, 11], [20, 21]], [[30, 31]]]
    # The iterable variant streams the same batches.
    wrapper.calls.clear()
    evaluator.compute_suffix_log_probabilities(
        dataset.to_iterable_dataset(), sampling_parameters=TextSamplingParameters(top_k=1)
    )
    assert wrapper.calls == [[[10, 11], [20, 21]], [[30, 31]]]


def test_evaluator_rejects_invalid_batch_size():
    with pytest.raises(ValueError, match="batch_size"):
        DiscoverableExtraction(_EchoTopKWrapper(), batch_size=0)


def test_extraction_rates_matches_rate_per_budget():
    log_probabilities = [math.log(0.2), math.log(0.01)]
    n_values = np.array([1, 4, 100])

    rates = discoverable_extraction_rates(log_probabilities, n_values, p=0.5)

    assert rates.tolist() == [discoverable_extraction_rate(log_probabilities, n, p=0.5) for n in n_values]
    assert rates.tolist() == [0.0, 0.5, 1.0]


class _WordTokenizer:
    """Tokenizer stub mapping each whitespace-separated word to its integer value."""

    def __call__(self, texts, add_special_tokens, truncation, max_length):
        assert not add_special_tokens and truncation
        return {"input_ids": [[int(word) for word in text.split()][:max_length] for text in texts]}


def test_make_prefix_suffix_dataset_splits_and_drops_short_texts():
    dataset = Dataset.from_dict({"text": ["1 2 3 4", "5 6", "7 8 9"], "membership": [True, False, False]})

    split = make_prefix_suffix_dataset(dataset, _WordTokenizer(), prefix_length=2, suffix_length=1)  # type: ignore[arg-type]

    assert split["prefix"] == [[1, 2], [7, 8]]
    assert split["suffix"] == [[3], [9]]
    # Other columns stay aligned with the examples.
    assert split["membership"] == [True, False]


def test_make_prefix_suffix_dataset_rejects_empty_split():
    with pytest.raises(ValueError, match="must be >= 1"):
        make_prefix_suffix_dataset(Dataset.from_dict({"text": ["1"]}), _WordTokenizer(), 0, 1)  # type: ignore[arg-type]
