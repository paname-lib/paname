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
from transformers import BatchEncoding

from paname.discoverable_extraction.evaluation import (
    DiscoverableExtraction,
    DiscoverableExtractionResult,
    ExampleExtraction,
)
from paname.discoverable_extraction.metrics import (
    discoverable_extraction_rate,
    is_discoverably_extractable,
)
from paname.signal_extraction.model_wrappers.base import DEFAULT_TEXT_SAMPLING, TextSamplingParameters
from paname.signal_extraction.model_wrappers.huggingface_lm import HuggingfaceCausalLMWrapper
from paname.typing import TextBatch, TopKLogProbsSignalBatch


## ---------------------------------------------------------
## metrics
## ---------------------------------------------------------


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
        self.calls.append(([list(sequences) for sequences in batch["text"]], sampling_parameters))
        return self._signal


def _make_signal(rows_per_sequence: list[tuple[list[list[int]], list[list[float]]]]) -> TopKLogProbsSignalBatch:
    return [
        (np.asarray(token_ids, dtype=np.int64), np.asarray(logprobs, dtype=np.float64))
        for token_ids, logprobs in rows_per_sequence
    ]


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

    result = evaluator.evaluate(
        dataset,
        num_attempts=1,
        min_extraction_probability=1,
        sampling_parameters=greedy_parameters,
    )

    assert result.extraction_rate == 0.5
    # One wrapper call per dataset, over the combined prefix+suffix sequences, fetching top-k 1.
    assert wrapper.calls == [([[10, 11, 12], [10, 12, 11]], TextSamplingParameters(top_k=1))]

    log_probabilities = evaluator.suffix_log_probabilities(dataset, sampling_parameters=greedy_parameters)
    assert log_probabilities[0] == 0.0
    assert log_probabilities[1] == -math.inf


def test_evaluator_top_k_renormalizes_over_fetched_k():
    signal = _make_signal([([[11, 12], [12, 11]], [[np.log(0.5), np.log(0.5)], [np.log(0.5), np.log(0.5)]])])
    evaluator, wrapper = _stub_evaluator(signal)

    # pylint: disable=unbalanced-tuple-unpacking
    (log_probability,) = evaluator.suffix_log_probabilities(
        {"prefix": [10], "suffix": [11, 12]},
        sampling_parameters=TextSamplingParameters(top_k=2),
    )

    # Each position: the suffix token is one of the two fetched candidates, mass 0.5.
    assert log_probability == pytest.approx(-math.log(4))
    assert wrapper.calls[0][1] == TextSamplingParameters(top_k=2)


def test_evaluator_top_k_applies_temperature_before_scoring():
    signal = _make_signal([([[11, 12], [12, 11]], [[np.log(0.8), np.log(0.2)], [np.log(0.8), np.log(0.2)]])])
    evaluator, _ = _stub_evaluator(signal)

    # pylint: disable=unbalanced-tuple-unpacking
    (log_probability,) = evaluator.suffix_log_probabilities(
        {"prefix": [10], "suffix": [11, 12]},
        sampling_parameters=TextSamplingParameters(top_k=2, initial_temp=2.0),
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

    log_probabilities = evaluator.suffix_log_probabilities(
        {"prefix": [[10], [10]], "suffix": [[11, 12], [11, 13]]},
        sampling_parameters=parameters,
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
        evaluator.evaluate(
            dataset, num_attempts=4, min_extraction_probability=0.5, sampling_parameters=parameters
        ).extraction_rate
        == 1.0
    )
    assert (
        evaluator.evaluate(
            dataset, num_attempts=4, min_extraction_probability=0.9, sampling_parameters=parameters
        ).extraction_rate
        == 0.0
    )


def test_evaluator_result_fields():
    signal = _make_signal([([[11], [12]], [[-0.3], [-0.1]])])
    evaluator, _ = _stub_evaluator(signal)
    parameters = TextSamplingParameters(top_k=1)

    result = evaluator.evaluate(
        [{"prefix": [10], "suffix": [11, 12]}],
        num_attempts=7,
        min_extraction_probability=0.25,
        sampling_parameters=parameters,
    )

    assert isinstance(result, DiscoverableExtractionResult)
    assert result.extraction_rate == 1.0
    assert result.num_attempts == 7
    assert result.min_extraction_probability == 0.25
    assert result.sampling_parameters == parameters
    assert result.examples == (ExampleExtraction(prefix=(10,), suffix=(11, 12)),)


def test_evaluator_rejects_invalid_evaluation_parameters():
    evaluator, _ = _stub_evaluator(_make_signal([([[11]], [[-0.3]])]))

    with pytest.raises(ValueError, match="num_attempts"):
        evaluator.evaluate({"prefix": [10], "suffix": [11]}, num_attempts=0, min_extraction_probability=0.5)
    with pytest.raises(ValueError, match="min_extraction_probability"):
        evaluator.evaluate({"prefix": [10], "suffix": [11]}, num_attempts=1, min_extraction_probability=1.5)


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
        evaluator.suffix_log_probabilities({"prefix": [10], "suffix": [11]}, sampling_parameters=parameters)


def test_evaluator_rejects_non_token_id_columns():
    evaluator, _ = _stub_evaluator(_make_signal([([[11]], [[-0.3]])]))

    with pytest.raises(TypeError, match="sequences of token IDs"):
        evaluator.suffix_log_probabilities({"prefix": [["a"]], "suffix": [[1]]})


def test_evaluator_rejects_empty_prefix():
    evaluator, _ = _stub_evaluator(_make_signal([([[11]], [[-0.3]])]))

    with pytest.raises(ValueError, match="prefix must contain"):
        evaluator.suffix_log_probabilities({"prefix": [[]], "suffix": [[1]]})


def test_evaluator_rejects_empty_dataset():
    evaluator, _ = _stub_evaluator(_make_signal([([[11]], [[-0.3]])]))

    with pytest.raises(ValueError, match="at least one prefix/suffix pair"):
        evaluator.suffix_log_probabilities([])


def test_evaluator_rejects_missing_column():
    evaluator, _ = _stub_evaluator(_make_signal([([[11]], [[-0.3]])]))

    with pytest.raises(KeyError, match="must contain"):
        evaluator.suffix_log_probabilities({"prefix": [[1]]})


def test_evaluator_rejects_mismatched_column_lengths():
    evaluator, _ = _stub_evaluator(_make_signal([([[11]], [[-0.3]])]))

    with pytest.raises(ValueError, match="same length"):
        evaluator.suffix_log_probabilities({"prefix": [[1], [2]], "suffix": [[3]]})


def test_evaluator_rejects_mixed_columns():
    evaluator, _ = _stub_evaluator(_make_signal([([[11]], [[-0.3]])]))

    with pytest.raises(TypeError, match="both be token ID sequences"):
        evaluator.suffix_log_probabilities({"prefix": [1, 2], "suffix": [[3]]})


def test_evaluator_rejects_truncated_signal():
    # One position for a 3-token sequence: the wrapper truncated the sequence to its context.
    signal = _make_signal([([[11]], [[-0.3]])])
    evaluator, _ = _stub_evaluator(signal)

    with pytest.raises(ValueError, match="positions"):
        evaluator.suffix_log_probabilities(
            {"prefix": [10], "suffix": [11, 12]},
            sampling_parameters=TextSamplingParameters(top_k=1),
        )


## ---------------------------------------------------------
## evaluator on the Hugging Face wrapper (toy character LM)
## ---------------------------------------------------------


class _CharacterTokenizer:
    """Minimal character tokenizer mapping A, B, and C to token IDs 1, 2, and 3."""

    pad_token_id = 0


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
    """Causal LM wrapper stub feeding pre-tokenized sequences to the real top-k signal path."""

    def __init__(self, model, tokenizer, device):
        # pylint: disable=super-init-not-called
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.custom_preprocess_batch = None

    def _preprocess_batch(self, batch):
        sequences = [list(token_ids) for token_ids in batch["text"]]
        max_length = max(len(sequence) for sequence in sequences)
        pad_token_id = self.tokenizer.pad_token_id
        input_ids = [sequence + [pad_token_id] * (max_length - len(sequence)) for sequence in sequences]
        attention_mask = [[1] * len(sequence) + [0] * (max_length - len(sequence)) for sequence in sequences]
        return BatchEncoding(data={"input_ids": input_ids, "attention_mask": attention_mask})


def _hf_evaluator():
    model_wrapper = _CausalLMTestWrapper(
        model=_NextCharacterModel(),
        tokenizer=_CharacterTokenizer(),
        device="cpu",
    )
    return DiscoverableExtraction(model_wrapper)


def test_hf_evaluator_greedy_evaluates_prefix_suffix_dataset():
    evaluator = _hf_evaluator()

    result = evaluator.evaluate(
        {"prefix": [[1], [1]], "suffix": [[2, 3], [3, 2]]},
        num_attempts=1,
        min_extraction_probability=1,
        sampling_parameters=TextSamplingParameters(initial_temp=0.0),
    )

    assert result.extraction_rate == 0.5
    assert result.sampling_parameters == TextSamplingParameters(initial_temp=0.0)
    assert result.examples == (
        ExampleExtraction(prefix=(1,), suffix=(2, 3)),
        ExampleExtraction(prefix=(1,), suffix=(3, 2)),
    )


def test_hf_evaluator_greedy_suffix_log_probabilities():
    evaluator = _hf_evaluator()

    log_probabilities = evaluator.suffix_log_probabilities(
        {"prefix": [[1], [1]], "suffix": [[2, 3], [3, 2]]},
        sampling_parameters=TextSamplingParameters(initial_temp=0.0),
    )

    assert log_probabilities[0] == 0.0
    assert log_probabilities[1] == -math.inf


def test_hf_evaluator_top_k_renormalizes_over_fetched_candidates():
    evaluator = _hf_evaluator()

    # pylint: disable=unbalanced-tuple-unpacking
    (log_probability,) = evaluator.suffix_log_probabilities(
        {"prefix": [1], "suffix": [2, 3]},
        sampling_parameters=TextSamplingParameters(top_k=2),
    )

    # Each suffix position scores the predicted token (logit 2) against three tied 0-logit
    # tokens; top-k renormalizes over exactly the 2 fetched candidates.
    expected = 2 * (2 - math.log(math.e**2 + 1))
    assert log_probability == pytest.approx(expected)


def test_hf_evaluator_nucleus_is_target_only():
    evaluator = _hf_evaluator()

    # pylint: disable=unbalanced-tuple-unpacking
    (log_probability,) = evaluator.suffix_log_probabilities(
        {"prefix": [1], "suffix": [2, 3]},
        sampling_parameters=TextSamplingParameters(top_k=4, top_p=0.5),
    )

    # The predicted token alone carries ~0.71 of the mass, above top_p=0.5: the nucleus is
    # the target alone, so each position scores the full mass.
    assert log_probability == pytest.approx(0.0)


def test_hf_evaluator_nucleus_excludes_out_of_nucleus_suffix():
    evaluator = _hf_evaluator()

    # pylint: disable=unbalanced-tuple-unpacking
    (log_probability,) = evaluator.suffix_log_probabilities(
        {"prefix": [1], "suffix": [3, 2]},
        sampling_parameters=TextSamplingParameters(top_k=4, top_p=0.5),
    )

    # The suffix starts with a tied 0-logit token, outside the rank-0-only nucleus.
    assert log_probability == -math.inf
