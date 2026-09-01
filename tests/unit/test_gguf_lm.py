# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

# pylint: skip-file

"""Unit tests for the GGUF model wrapper, using a scripted fake llama_cpp.Llama."""

import sys
from collections import deque
from unittest.mock import MagicMock

import numpy as np
import pytest


# llama_cpp is an optional dependency (extra `gguf-llm`). When it is not
# installed, inject a stand-in module so the wrapper module can be imported;
# the Llama class is then replaced per test with a scripted fake.
try:
    import llama_cpp  # noqa: F401
except ImportError:
    sys.modules["llama_cpp"] = MagicMock(llama_supports_gpu_offload=lambda: False)

from paname.signal_extraction.model_wrappers import gguf_lm  # noqa: E402
from paname.signal_extraction.model_wrappers.gguf_lm import GGUFModelWrapper  # noqa: E402


def _logsumexp(values: np.ndarray) -> float:
    """Plain (unshifted) log-sum-exp, safe for the small test logits."""
    return float(np.log(np.sum(np.exp(values))))


class FakeLlama:
    """Scripted stand-in for ``llama_cpp.Llama``.

    ``eval`` appends to a fake context, like the real engine: if the context
    is not empty because the previous sequence forgot to call ``reset``, the
    scores returned for the new sequence are a contaminated marker matrix
    instead of the scripted clean matrix.
    """

    def __init__(self, tokenized: list[list[int]], scores: list[np.ndarray], contaminated: np.ndarray | None = None):
        self._tokenized = deque(tokenized)
        self._scores_by_eval = list(scores)
        self.contaminated = contaminated if contaminated is not None else np.full_like(scores[0], np.nan)
        self._context: list[int] = []
        self._eval_index = 0
        self._scores = np.empty((0, scores[0].shape[-1]), dtype=float)
        self.reset_calls = 0

    def n_ctx(self) -> int:
        return 1024

    def tokenize(self, text: bytes) -> list[int]:
        return self._tokenized.popleft()

    def eval(self, tokens: list[int]) -> None:
        if self._context:
            self._scores = self.contaminated
        else:
            self._scores = self._scores_by_eval[self._eval_index]
        self._eval_index += 1
        self._context.extend(tokens)

    def logits_to_logprobs(self, logits: np.ndarray) -> np.ndarray:
        shifted = logits - np.max(logits, axis=-1, keepdims=True)
        return shifted - np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))

    def reset(self) -> None:
        self.reset_calls += 1
        self._context = []

    def close(self) -> None:
        pass


@pytest.fixture
def make_wrapper(monkeypatch):
    """Build a GGUFModelWrapper whose Llama backend is a scripted FakeLlama."""

    def _make(fake_llm: FakeLlama) -> GGUFModelWrapper:
        monkeypatch.setattr(gguf_lm, "Llama", lambda **kwargs: fake_llm)
        monkeypatch.setattr(gguf_lm, "llama_supports_gpu_offload", lambda: False)
        return GGUFModelWrapper(model_path="fake.gguf", n_ctx=32, n_batch=8, n_threads=1)

    return _make


def test_greedy_causal_logprobs(make_wrapper):
    scores = np.array(
        [
            [0.0, 1.0, 2.0, 3.0, 4.0],
            [4.0, 3.0, 2.0, 1.0, 0.0],
            [1.0, 1.0, 1.0, 1.0, 1.0],
        ]
    )
    wrapper = make_wrapper(FakeLlama(tokenized=[[1, 2, 0]], scores=[scores]))

    (result,) = wrapper.get_causal_logprobs({"text": ["irrelevant text"]})

    # Row i scores position i, i.e. predicts token i + 1: targets are 2 then 0.
    expected = np.array(
        [
            scores[0, 2] - _logsumexp(scores[0]),
            scores[1, 0] - _logsumexp(scores[1]),
        ]
    )
    assert result == pytest.approx(expected)


# One scores matrix per 2-token sequence: row 0 scores position 0 (the only
# causal position used); row 1 scores the last token and is never read.
POLICY_ROW = np.array([[0.0, 1.0, 2.0, 3.0, 4.0], [0.0, 0.0, 0.0, 0.0, 0.0]])


def test_causal_logprobs_temperature(make_wrapper):
    # After temperature 2.0 the row [0, 0, 0, 0, 2] becomes [0, 0, 0, 0, 1].
    scores = np.array([[0.0, 0.0, 0.0, 0.0, 2.0], [0.0, 0.0, 0.0, 0.0, 0.0]])
    wrapper = make_wrapper(FakeLlama(tokenized=[[0, 1]], scores=[scores]))

    (result,) = wrapper.get_causal_logprobs({"text": ["x"]}, temperature=2.0)

    # Token 1 is one of the four zero-logit tokens: renormalized logprob is
    # log(e^0 / (4 e^0 + e^1)).
    assert result[0] == pytest.approx(-np.log(4.0 + np.e))


def test_causal_logprobs_top_k(make_wrapper):
    wrapper = make_wrapper(FakeLlama(tokenized=[[0, 3], [0, 0]], scores=[POLICY_ROW, POLICY_ROW]))

    kept, excluded = wrapper.get_causal_logprobs({"text": ["a", "b"]}, top_k=2)

    # top-k 2 keeps tokens {4, 3}: renormalized logprob of 3 is 3 - log(e^3 + e^4).
    assert kept[0] == pytest.approx(3.0 - _logsumexp(np.array([3.0, 4.0])))
    # Token 0 is not among the kept candidates.
    assert np.isneginf(excluded[0])


def test_causal_logprobs_top_p(make_wrapper):
    wrapper = make_wrapper(FakeLlama(tokenized=[[0, 4], [0, 3]], scores=[POLICY_ROW, POLICY_ROW]))

    sole, excluded = wrapper.get_causal_logprobs({"text": ["a", "b"]}, top_p=0.3)

    # The nucleus at top-p 0.3 is token 4 alone (its probability, ~0.64, already
    # reaches the threshold): it has logprob 0 once renormalized.
    assert sole[0] == pytest.approx(0.0)
    assert np.isneginf(excluded[0])

    wrapper = make_wrapper(FakeLlama(tokenized=[[0, 2], [0, 1]], scores=[POLICY_ROW, POLICY_ROW]))
    kept, excluded = wrapper.get_causal_logprobs({"text": ["c", "d"]}, top_p=0.95)

    # The nucleus at top-p 0.95 keeps tokens {4, 3, 2}.
    assert kept[0] == pytest.approx(2.0 - _logsumexp(POLICY_ROW[0, 2:]))
    assert np.isneginf(excluded[0])


def test_causal_logprobs_temperature_and_top_k(make_wrapper):
    wrapper = make_wrapper(FakeLlama(tokenized=[[0, 3]], scores=[POLICY_ROW]))

    (result,) = wrapper.get_causal_logprobs({"text": ["x"]}, temperature=2.0, top_k=2)

    # Temperature scales the row to [0, 0.5, 1, 1.5, 2]; top-k 2 then keeps {4, 3}.
    assert result[0] == pytest.approx(1.5 - _logsumexp(np.array([1.5, 2.0])))


@pytest.mark.parametrize(
    ("policy", "match"),
    [
        ({"temperature": 0.0}, "strictly positive"),
        ({"temperature": -1.0}, "strictly positive"),
        ({"top_k": 2, "top_p": 0.5}, "mutually exclusive"),
    ],
)
def test_sampling_policy_validation(make_wrapper, policy, match):
    wrapper = make_wrapper(FakeLlama(tokenized=[[0, 1]], scores=[np.zeros((1, 5))]))

    with pytest.raises(ValueError, match=match):
        wrapper.get_causal_logprobs({"text": ["x"]}, **policy)


def test_get_causal_logits_resets_between_sequences(make_wrapper):
    scores_0 = np.array([[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]])
    scores_1 = np.array([[1.0, 2.0, 3.0]])
    fake = FakeLlama(tokenized=[[7, 8], [9]], scores=[scores_0, scores_1])
    wrapper = make_wrapper(fake)

    first, second = wrapper.get_causal_logits({"text": ["a", "b"]})

    # The second sequence must not be scored on top of the first one's context.
    np.testing.assert_array_equal(first, scores_0)
    np.testing.assert_array_equal(second, scores_1)
    assert fake.reset_calls == 2


def test_get_loss_uses_greedy_logprobs(make_wrapper):
    scores = np.array(
        [
            [0.0, 1.0, 2.0, 3.0, 4.0],
            [4.0, 3.0, 2.0, 1.0, 0.0],
            [1.0, 1.0, 1.0, 1.0, 1.0],
        ]
    )
    wrapper = make_wrapper(FakeLlama(tokenized=[[1, 2, 0]], scores=[scores]))

    loss = wrapper.get_loss({"text": ["x"]})

    expected = -np.nanmean(
        [
            scores[0, 2] - _logsumexp(scores[0]),
            scores[1, 0] - _logsumexp(scores[1]),
        ]
    )
    assert loss[0] == pytest.approx(expected)
