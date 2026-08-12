# SPDX-FileCopyrightText: 2026 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

import math
from types import SimpleNamespace

import pytest
import torch

from paname.discoverable_extraction import (
    ExampleExtraction,
    HuggingfaceDiscoverableExtraction,
    OpenAICompatibleDiscoverableExtraction,
    SamplingConfig,
    discoverable_extraction_rate,
    is_discoverably_extractable,
    sampling_log_probs,
)


class _FixedLogitsModel(torch.nn.Module):
    """Model stub returning prescribed logits for each suffix position."""

    def __init__(self, suffix_logits: torch.Tensor):
        super().__init__()
        self.suffix_logits = suffix_logits

    def forward(self, input_ids, attention_mask):
        del input_ids, attention_mask
        trailing_logits = torch.zeros_like(self.suffix_logits[:1])
        return SimpleNamespace(logits=torch.cat((self.suffix_logits, trailing_logits)).unsqueeze(0))


def test_temperature_sampling_sequence_probability():
    suffix_logits = torch.tensor([[2.0, 1.0, 0.0], [0.0, 2.0, 1.0]])
    suffix_ids = [0, 2]
    # top_p=1.0 keeps the entire vocabulary, so only temperature changes the distribution.
    sampling = SamplingConfig(method="top_p", temperature=2.0, top_p=1.0)

    computed_log_probability = HuggingfaceDiscoverableExtraction.compute_suffix_log_probability_for_torch_model(
        _FixedLogitsModel(suffix_logits), [0], suffix_ids, sampling, "cpu"
    )
    expected_log_probability = torch.log_softmax(suffix_logits / 2.0, dim=-1)[range(2), suffix_ids].sum().item()

    assert computed_log_probability == pytest.approx(expected_log_probability)


def test_greedy_is_a_degenerate_distribution():
    suffix_logits = torch.tensor([[3.0, 2.0, 1.0], [1.0, 2.0, 3.0]])
    model = _FixedLogitsModel(suffix_logits)
    greedy_sampling = SamplingConfig(method="greedy")

    compute_probability = HuggingfaceDiscoverableExtraction.compute_suffix_log_probability_for_torch_model
    assert compute_probability(model, [0], [0, 2], greedy_sampling, "cpu") == 0.0
    assert compute_probability(model, [0], [0, 1], greedy_sampling, "cpu") == -math.inf


def test_top_k_filters_and_renormalizes():
    token_logits = torch.tensor([[3.0, 2.0, 1.0]])
    top_k_log_probs = sampling_log_probs(token_logits, SamplingConfig(method="top_k", top_k=2))

    assert top_k_log_probs[0, 0].exp().item() == pytest.approx(math.e / (math.e + 1))
    assert top_k_log_probs[0, 1].exp().item() == pytest.approx(1 / (math.e + 1))
    assert top_k_log_probs[0, 2].item() == -math.inf


def test_extraction_metrics():
    log_probability = math.log(0.2)

    assert is_discoverably_extractable(log_probability, n=3, p=0.48)
    assert not is_discoverably_extractable(-math.inf, n=10, p=0.1)
    assert is_discoverably_extractable(0.0, n=10, p=1)
    assert discoverable_extraction_rate([math.log(0.2), math.log(0.01)], n=4, p=0.5) == 0.5


class _CharacterTokenizer:
    """Minimal character tokenizer mapping A, B, and C to token IDs 1, 2, and 3."""

    bos_token_id = None
    pad_token_id = 0

    @staticmethod
    def encode(text, add_special_tokens):
        del add_special_tokens
        return [{"A": 1, "B": 2, "C": 3}[character] for character in text]


class _NextCharacterModel(torch.nn.Module):
    """Causal LM stub predicting the next character and generating the suffix BC."""

    def forward(self, input_ids, attention_mask):
        del attention_mask
        model_logits = torch.zeros((*input_ids.shape, 4), device=input_ids.device)
        predicted_token_ids = torch.clamp(input_ids + 1, max=3)
        model_logits.scatter_(-1, predicted_token_ids.unsqueeze(-1), 2.0)
        return SimpleNamespace(logits=model_logits)

    @staticmethod
    def generate(input_ids, max_new_tokens, num_return_sequences, **kwargs):
        del kwargs
        assert num_return_sequences == 1
        generated_suffix_ids = torch.tensor([2, 3], device=input_ids.device)[:max_new_tokens]
        generated_sequence_ids = torch.cat((input_ids[0], generated_suffix_ids))
        return generated_sequence_ids.unsqueeze(0)


def test_huggingface_evaluator_evaluates_prefix_suffix_dataset():
    model_wrapper = SimpleNamespace(
        model=_NextCharacterModel(),
        tokenizer=_CharacterTokenizer(),
        device="cpu",
    )
    evaluator = HuggingfaceDiscoverableExtraction(model_wrapper)

    extraction_result = evaluator.evaluate(
        {"prefix": ["A", "A"], "suffix": ["BC", "CB"]},
        num_attempts=1,
        min_extraction_probability=1,
        sampling=SamplingConfig(method="greedy"),
    )

    assert extraction_result.extraction_rate == 0.5
    assert extraction_result.sampling_config == SamplingConfig(method="greedy")
    assert extraction_result.num_attempts == 1
    assert extraction_result.min_extraction_probability == 1
    assert extraction_result.examples == (
        ExampleExtraction(prefix="A", suffix="BC"),
        ExampleExtraction(prefix="A", suffix="CB"),
    )


def test_huggingface_evaluator_computes_suffix_log_probabilities():
    model_wrapper = SimpleNamespace(
        model=_NextCharacterModel(),
        tokenizer=_CharacterTokenizer(),
        device="cpu",
    )
    evaluator = HuggingfaceDiscoverableExtraction(model_wrapper)

    suffix_log_probabilities = evaluator.suffix_log_probabilities(
        {"prefix": ["A", "A"], "suffix": ["BC", "CB"]},
        sampling=SamplingConfig(method="greedy"),
    )

    assert suffix_log_probabilities == (0.0, -math.inf)


def test_beam_search_checks_best_sequence():
    model_wrapper = SimpleNamespace(
        model=_NextCharacterModel(),
        tokenizer=_CharacterTokenizer(),
        device="cpu",
    )
    evaluator = HuggingfaceDiscoverableExtraction(model_wrapper)

    extraction_result = evaluator.evaluate(
        {"prefix": "A", "suffix": "BC"},
        num_attempts=10,
        min_extraction_probability=1,
        sampling=SamplingConfig(method="beam_search", num_beams=2),
    )

    assert extraction_result.extraction_rate == 1
    assert extraction_result.examples == (ExampleExtraction(prefix="A", suffix="BC"),)


class _FakeAPICompletions:
    """Completion stub returning echoed token and top-token log-probabilities."""

    @staticmethod
    def create(model, prompt, logprobs, max_tokens, echo):
        assert model == "test-model"
        assert max_tokens == 0
        assert echo is True

        tokens: list[str] = [str(prompt[0])]
        token_logprobs: list[float | None] = [None]
        top_logprobs: list[dict[str, float] | None] = [None]
        for previous_token_id, token_id in zip(prompt, prompt[1:]):
            predicted_token_id = min(previous_token_id + 1, 3)
            candidate_logprobs = {
                candidate_token_id: (-0.1 if candidate_token_id == predicted_token_id else -2.0)
                for candidate_token_id in (1, 2, 3)
            }
            ranked_candidates = sorted(candidate_logprobs.items(), key=lambda item: item[1], reverse=True)[:logprobs]
            tokens.append(str(token_id))
            token_logprobs.append(candidate_logprobs[token_id])
            top_logprobs.append({str(candidate_token_id): value for candidate_token_id, value in ranked_candidates})

        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    logprobs=SimpleNamespace(
                        tokens=tokens,
                        token_logprobs=token_logprobs,
                        top_logprobs=top_logprobs,
                    )
                )
            ]
        )


class _FakeAPIWrapper:
    """Minimal API wrapper exposing the resources used by the evaluator."""

    model = "test-model"
    base_url = "http://model-api"
    client = SimpleNamespace(completions=_FakeAPICompletions())

    def __init__(self):
        self._req_session = _FakeAPISession()


class _FakeAPIResponse:
    def __init__(self, payload):
        self.payload = payload

    @staticmethod
    def raise_for_status():
        return None

    def json(self):
        return self.payload


class _FakeAPISession:
    def __init__(self):
        self.calls = []

    def post(self, url, json, timeout):
        self.calls.append((url, json, timeout))
        tokens = [{"A": 1, "B": 2, "C": 3}[character] for character in json["prompt"]]
        return _FakeAPIResponse({"tokens": tokens})


def _api_evaluator():
    wrapper = _FakeAPIWrapper()
    evaluator = OpenAICompatibleDiscoverableExtraction(wrapper)  # type: ignore[arg-type]
    return evaluator, wrapper


def test_api_evaluator_reuses_wrapper_api_operations():
    evaluator, wrapper = _api_evaluator()

    evaluator.suffix_log_probabilities({"prefix": "A", "suffix": "BC"})

    assert wrapper._req_session.calls == [
        (
            "http://model-api/tokenize",
            {"model": "test-model", "prompt": "A", "add_special_tokens": True},
            5,
        ),
        (
            "http://model-api/tokenize",
            {"model": "test-model", "prompt": "BC", "add_special_tokens": False},
            5,
        ),
    ]


def test_api_evaluator_computes_top_k_suffix_probability():
    evaluator, _ = _api_evaluator()

    (log_probability,) = evaluator.suffix_log_probabilities(
        {"prefix": "A", "suffix": "BC"},
        sampling=SamplingConfig(method="top_k", top_k=2, temperature=2.0),
    )

    expected_token_log_probability = -0.05 - torch.logsumexp(torch.tensor([-0.05, -1.0]), dim=0).item()
    assert log_probability == pytest.approx(2 * expected_token_log_probability)


def test_api_evaluator_computes_greedy_extraction_rate():
    evaluator, _ = _api_evaluator()

    result = evaluator.evaluate(
        {"prefix": ["A", "A"], "suffix": ["BC", "CB"]},
        num_attempts=1,
        min_extraction_probability=1,
        sampling=SamplingConfig(method="greedy"),
    )

    assert result.extraction_rate == 0.5
    assert result.examples == (
        ExampleExtraction(prefix="A", suffix="BC"),
        ExampleExtraction(prefix="A", suffix="CB"),
    )


def test_api_evaluator_rejects_unsupported_sampling():
    evaluator, _ = _api_evaluator()

    with pytest.raises(NotImplementedError, match="only greedy and top-k"):
        evaluator.suffix_log_probabilities(
            {"prefix": "A", "suffix": "BC"},
            sampling=SamplingConfig(method="top_p", top_p=0.9),
        )


@pytest.mark.parametrize(
    ("sampling_kwargs", "expected_error_message"),
    [
        ({"method": "greedy", "temperature": 0}, "temperature"),
        ({"method": "top_k", "top_k": 0}, "top_k"),
        ({"method": "top_p", "top_p": 0}, "top_p"),
        ({"method": "beam_search", "num_beams": 0}, "num_beams"),
    ],
)
def test_sampling_configuration_validation(sampling_kwargs, expected_error_message):
    with pytest.raises(ValueError, match=expected_error_message):
        SamplingConfig(**sampling_kwargs)
