# SPDX-FileCopyrightText: 2026 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

import math
from types import SimpleNamespace
from typing import cast

import pytest
import torch
from transformers import BatchEncoding

from paname.discoverable_extraction import (
    DiscoverableExtraction,
    ExampleExtraction,
    SamplingConfig,
    SamplingMethod,
    discoverable_extraction_rate,
    is_discoverably_extractable,
)
from paname.signal_extraction.model_wrappers.huggingface_lm import HuggingfaceCausalLMWrapper
from paname.signal_extraction.model_wrappers.online_api_lm import OpenAICompatibleLLMWrapper


def test_extraction_metrics():
    log_probability = math.log(0.2)

    assert is_discoverably_extractable(log_probability, n=3, p=0.48)
    assert not is_discoverably_extractable(-math.inf, n=10, p=0.1)
    assert is_discoverably_extractable(0.0, n=10, p=1)
    assert discoverable_extraction_rate([math.log(0.2), math.log(0.01)], n=4, p=0.5) == 0.5


class _CharacterTokenizer:
    """Minimal character tokenizer mapping A, B, and C to token IDs 1, 2, and 3."""

    pad_token_id = 0


class _NextCharacterModel(torch.nn.Module):
    """Causal LM stub predicting the next character."""

    def forward(self, input_ids, attention_mask):
        del attention_mask
        model_logits = torch.zeros((*input_ids.shape, 4), device=input_ids.device)
        predicted_token_ids = torch.clamp(input_ids + 1, max=3)
        model_logits.scatter_(-1, predicted_token_ids.unsqueeze(-1), 2.0)
        return SimpleNamespace(logits=model_logits)


# pylint: disable=duplicate-bases
class _CausalLMTestWrapper(HuggingfaceCausalLMWrapper):
    """Causal LM wrapper stub that keeps the protocol surface of the real wrapper."""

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


def test_huggingface_evaluator_evaluates_prefix_suffix_dataset():
    evaluator = _hf_evaluator()

    extraction_result = evaluator.evaluate(
        {"prefix": [[1], [1]], "suffix": [[2, 3], [3, 2]]},
        num_attempts=1,
        min_extraction_probability=1,
        sampling=SamplingConfig(method=SamplingMethod.GREEDY),
    )

    assert extraction_result.extraction_rate == 0.5
    assert extraction_result.sampling_config == SamplingConfig(method=SamplingMethod.GREEDY)
    assert extraction_result.num_attempts == 1
    assert extraction_result.min_extraction_probability == 1
    assert extraction_result.examples == (
        ExampleExtraction(prefix=[1], suffix=[2, 3]),
        ExampleExtraction(prefix=[1], suffix=[3, 2]),
    )


def test_huggingface_evaluator_computes_suffix_log_probabilities():
    evaluator = _hf_evaluator()

    suffix_log_probabilities = evaluator.suffix_log_probabilities(
        {"prefix": [[1], [1]], "suffix": [[2, 3], [3, 2]]},
        sampling=SamplingConfig(method=SamplingMethod.GREEDY),
    )

    assert suffix_log_probabilities == (0.0, -math.inf)


def test_huggingface_evaluator_computes_top_k_suffix_log_probabilities():
    evaluator = _hf_evaluator()

    # pylint: disable=unbalanced-tuple-unpacking
    (log_probability,) = evaluator.suffix_log_probabilities(
        {"prefix": [1], "suffix": [2, 3]},
        sampling=SamplingConfig(method=SamplingMethod.TOP_K, top_k=2),
    )

    # Each suffix position scores logit 2 against three tied 0-logit tokens;
    # top-k renormalizes over exactly the k returned candidates, so the mass
    # is e**2 + 1 (the bumped token and one of the tied zeros).
    expected_log_probability = 2 * (2 - math.log(math.e**2 + 1))
    assert log_probability == pytest.approx(expected_log_probability)


def test_huggingface_evaluator_computes_top_p_suffix_log_probabilities():
    evaluator = _hf_evaluator()

    # pylint: disable=unbalanced-tuple-unpacking
    (log_probability,) = evaluator.suffix_log_probabilities(
        {"prefix": [1], "suffix": [2, 3]},
        sampling=SamplingConfig(method=SamplingMethod.TOP_P, temperature=2.0, top_p=0.8),
    )

    # After temperature 2.0, each suffix position scores logit 1 against three
    # tied 0-logit tokens; the nucleus keeps the predicted token and two of
    # the tied tokens, renormalizing the mass over e + 2.
    expected_log_probability = 2 * (1 - math.log(math.e + 2))
    assert log_probability == pytest.approx(expected_log_probability)


# pylint: disable=duplicate-bases
class _FakeAPIWrapper(OpenAICompatibleLLMWrapper):
    """Minimal API wrapper exposing the operations used by the evaluator."""

    def __init__(self):
        # pylint: disable=super-init-not-called
        self.model = "test-model"
        self.logprobs_calls: list[tuple[list[list[int]], int]] = []

    def _query_token_logprobs_and_top_logprobs(
        self, prompts: list[str] | list[list[int]], top_k: int = 1
    ) -> list[tuple[list[float | None], list[dict[str, float]]]]:
        token_ids_list = cast(list[list[int]], prompts)
        self.logprobs_calls.append((list(token_ids_list), top_k))
        results: list[tuple[list[float | None], list[dict[str, float]]]] = []
        for token_ids in token_ids_list:
            token_logprobs: list[float | None] = [None]
            top_logprobs_list: list[dict[str, float]] = [{}]
            for previous_token_id, token_id in zip(token_ids, token_ids[1:]):
                predicted_token_id = min(previous_token_id + 1, 3)
                candidate_logprobs = {
                    candidate_token_id: (-0.1 if candidate_token_id == predicted_token_id else -2.0)
                    for candidate_token_id in (1, 2, 3)
                }
                ranked_candidates = sorted(candidate_logprobs.items(), key=lambda item: item[1], reverse=True)[:top_k]
                token_logprobs.append(candidate_logprobs[token_id])
                top_logprobs_list.append(
                    {str(candidate_token_id): value for candidate_token_id, value in ranked_candidates}
                )
            results.append((token_logprobs, top_logprobs_list))
        return results


def _api_evaluator():
    wrapper = _FakeAPIWrapper()
    evaluator = DiscoverableExtraction(wrapper)
    return evaluator, wrapper


def test_api_evaluator_scores_cohort_with_single_wrapper_call():
    evaluator, wrapper = _api_evaluator()

    evaluator.suffix_log_probabilities({"prefix": [1], "suffix": [2, 3]})

    assert wrapper.logprobs_calls == [([[1, 2, 3]], 1)]


def test_api_evaluator_computes_top_k_suffix_probability():
    evaluator, _ = _api_evaluator()

    # pylint: disable=unbalanced-tuple-unpacking
    (log_probability,) = evaluator.suffix_log_probabilities(
        {"prefix": [1], "suffix": [2, 3]},
        sampling=SamplingConfig(method=SamplingMethod.TOP_K, top_k=2, temperature=2.0),
    )

    expected_token_log_probability = -0.05 - torch.logsumexp(torch.tensor([-0.05, -1.0]), dim=0).item()
    assert log_probability == pytest.approx(2 * expected_token_log_probability)


def test_api_evaluator_computes_greedy_extraction_rate():
    evaluator, _ = _api_evaluator()

    result = evaluator.evaluate(
        {"prefix": [[1], [1]], "suffix": [[2, 3], [3, 2]]},
        num_attempts=1,
        min_extraction_probability=1,
        sampling=SamplingConfig(method=SamplingMethod.GREEDY),
    )

    assert result.extraction_rate == 0.5
    assert result.examples == (
        ExampleExtraction(prefix=[1], suffix=[2, 3]),
        ExampleExtraction(prefix=[1], suffix=[3, 2]),
    )


def test_api_evaluator_rejects_unsupported_sampling():
    evaluator, _ = _api_evaluator()

    with pytest.raises(NotImplementedError, match="per-position top-k log-probabilities are available"):
        evaluator.suffix_log_probabilities(
            {"prefix": [1], "suffix": [2, 3]},
            sampling=SamplingConfig(method=SamplingMethod.TOP_P, top_p=0.9),
        )


@pytest.mark.parametrize(
    ("sampling_kwargs", "expected_error_message"),
    [
        ({"method": SamplingMethod.GREEDY, "temperature": 0}, "temperature"),
        ({"method": SamplingMethod.TOP_K, "top_k": 0}, "top_k"),
        ({"method": SamplingMethod.TOP_P, "top_p": 0}, "top_p"),
    ],
)
def test_sampling_configuration_validation(sampling_kwargs, expected_error_message):
    with pytest.raises(ValueError, match=expected_error_message):
        SamplingConfig(**sampling_kwargs)
