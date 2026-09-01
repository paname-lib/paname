# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

# pylint: skip-file

"""Unit tests for the vLLM offline model wrapper, using a scripted fake vllm backend."""

import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest


# vllm is an optional dependency (extra `vllm-llm`). When it is not installed,
# inject a stand-in module so the wrapper module can be imported; the LLM and
# SamplingParams classes are then replaced per test with scripted fakes.
try:
    import vllm  # noqa: F401
except ImportError:
    sys.modules["vllm"] = MagicMock()

from paname.signal_extraction.model_wrappers import vllm_offline_lm  # noqa: E402
from paname.signal_extraction.model_wrappers.vllm_offline_lm import VllmModelWrapper  # noqa: E402


class FakeLogprob:
    """Mimics vllm's Logprob object, which exposes a ``logprob`` attribute."""

    def __init__(self, logprob: float):
        self.logprob = logprob


def _lp(logprob: float) -> FakeLogprob:
    return FakeLogprob(logprob)


def _output(prompt_token_ids: list[int], prompt_logprobs: list[dict[int, FakeLogprob] | None]):
    return SimpleNamespace(prompt_token_ids=list(prompt_token_ids), prompt_logprobs=list(prompt_logprobs))


class FakeTokenizer:
    """Identity tokenizer: truncation and decoding are no-ops."""

    def __init__(self):
        self._texts: list[str] = []

    def __call__(self, texts, **kwargs):
        self._texts = list(texts)
        return {"input_ids": [[1] for _ in self._texts]}

    def batch_decode(self, input_ids):
        return list(self._texts)


class FakeVllmLLM:
    """Scripted stand-in for ``vllm.LLM``: ``generate`` returns canned outputs per prompt."""

    def __init__(self, outputs_by_prompt: dict[str, SimpleNamespace]):
        self.outputs_by_prompt = outputs_by_prompt
        self.prompts: list[list[str]] = []
        self.params: list[SimpleNamespace] = []

    def get_tokenizer(self):
        return FakeTokenizer()

    def generate(self, prompts, params):
        self.prompts.append(list(prompts))
        self.params.append(params)
        return [self.outputs_by_prompt[prompt] for prompt in prompts]


class FakeSamplingParams:
    def __init__(self, **kwargs):
        self.kwargs = kwargs


@pytest.fixture
def make_wrapper(monkeypatch):
    """Build a VllmModelWrapper whose vllm backend is a scripted FakeVllmLLM."""

    def _make(fake_llm: FakeVllmLLM) -> VllmModelWrapper:
        monkeypatch.setattr(vllm_offline_lm, "LLM", lambda **kwargs: fake_llm)
        monkeypatch.setattr(vllm_offline_lm, "SamplingParams", FakeSamplingParams)
        return VllmModelWrapper(model_path="fake-model", model_max_length=64)

    return _make


# Prompt of 3 tokens [10, 11, 12]: two causal positions.
# Position 1 (actual token 11): echoed top-1 is the actual token.
# Position 2 (actual token 12): echoed top-1 is token 9, vLLM adds token 12.
TWO_POSITION_OUTPUT = _output([10, 11, 12], [None, {11: _lp(-0.5)}, {9: _lp(-0.2), 12: _lp(-0.8)}])


def test_greedy_causal_logprobs(make_wrapper):
    fake = FakeVllmLLM({"a": TWO_POSITION_OUTPUT})
    wrapper = make_wrapper(fake)

    (result,) = wrapper.get_causal_logprobs({"text": ["a"]})

    np.testing.assert_allclose(result, [-0.5, -0.8])
    assert fake.params[0].kwargs["prompt_logprobs"] == 1


def test_get_loss(make_wrapper):
    fake = FakeVllmLLM({"a": TWO_POSITION_OUTPUT})
    wrapper = make_wrapper(fake)

    loss = wrapper.get_loss({"text": ["a"]})

    assert loss[0] == pytest.approx(-np.nanmean([-0.5, -0.8]))


def test_causal_logprobs_temperature(make_wrapper):
    fake = FakeVllmLLM({"a": TWO_POSITION_OUTPUT})
    wrapper = make_wrapper(fake)

    (result,) = wrapper.get_causal_logprobs({"text": ["a"]}, temperature=2.0)

    # Position 1: the actual token is the echoed top-1, so it has probability
    # 1 within the re-scored candidate set.
    assert result[0] == pytest.approx(0.0)
    # Position 2: the actual token is not the echoed top-1, so it is excluded.
    assert np.isneginf(result[1])


def test_causal_logprobs_top_k(make_wrapper):
    fake = FakeVllmLLM(
        {
            "a": _output(
                [10, 11, 12],
                [None, {11: _lp(-0.5), 21: _lp(-0.9)}, {9: _lp(-0.2), 31: _lp(-0.4), 12: _lp(-2.0)}],
            )
        }
    )
    wrapper = make_wrapper(fake)

    (result,) = wrapper.get_causal_logprobs({"text": ["a"]}, top_k=2)

    # Position 1: the actual token is in the echoed top-2: re-scored over both.
    assert result[0] == pytest.approx(-0.5 - np.log(np.exp(-0.5) + np.exp(-0.9)))
    # Position 2: the actual token is outside the echoed top-2.
    assert np.isneginf(result[1])
    assert fake.params[0].kwargs["prompt_logprobs"] == 2


def test_causal_logprobs_top_k_larger_than_echoed_candidates(make_wrapper):
    """``top_k`` larger than the number of candidates echoed by the backend.

    vLLM may echo fewer than ``top_k`` candidates for a position (e.g. a
    small vocabulary). The wrapper must then clamp the top-k cutoff to the
    smallest echoed candidate instead of indexing past the echoed list,
    keep the actual token, and re-score over the echoed candidates only.
    """
    # Only 2 candidates are echoed per position although 3 were requested.
    fake = FakeVllmLLM({"a": _output([10, 11], [None, {11: _lp(-0.5), 21: _lp(-0.9)}])})
    wrapper = make_wrapper(fake)

    (result,) = wrapper.get_causal_logprobs({"text": ["a"]}, top_k=3)

    # The backend was really asked for 3 candidates.
    assert fake.params[0].kwargs["prompt_logprobs"] == 3
    # The actual token is kept and re-scored over the 2 echoed candidates.
    assert result[0] == pytest.approx(-0.5 - np.log(np.exp(-0.5) + np.exp(-0.9)))


def test_causal_logprobs_temperature_and_top_k(make_wrapper):
    fake = FakeVllmLLM({"a": _output([10, 11], [None, {11: _lp(-0.5), 21: _lp(-0.9)}])})
    wrapper = make_wrapper(fake)

    (result,) = wrapper.get_causal_logprobs({"text": ["a"]}, temperature=2.0, top_k=2)

    assert result[0] == pytest.approx(-0.25 - np.log(np.exp(-0.25) + np.exp(-0.45)))


@pytest.mark.parametrize(
    ("policy", "error", "match"),
    [
        ({"temperature": 0.0}, ValueError, "strictly positive"),
        ({"temperature": -1.0}, ValueError, "strictly positive"),
        ({"top_k": 2, "top_p": 0.5}, ValueError, "mutually exclusive"),
        ({"top_p": 0.5}, NotImplementedError, "not supported"),
    ],
)
def test_sampling_policy_validation(make_wrapper, policy, error, match):
    fake = FakeVllmLLM({"a": _output([10, 11], [None, {11: _lp(-0.5)}])})
    wrapper = make_wrapper(fake)

    with pytest.raises(error, match=match):
        wrapper.get_causal_logprobs({"text": ["a"]}, **policy)


def test_missing_actual_token(make_wrapper):
    # The actual token 11 is not echoed at position 1 (defensive case).
    fake = FakeVllmLLM({"a": _output([10, 11], [None, {9: _lp(-0.2)}])})
    wrapper = make_wrapper(fake)

    (greedy,) = wrapper.get_causal_logprobs({"text": ["a"]})
    # The greedy signal drops the position, as before.
    assert greedy.size == 0

    (policy,) = wrapper.get_causal_logprobs({"text": ["a"]}, top_k=1)
    assert np.isneginf(policy[0])
