# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

import numpy as np
import pytest
from datasets import Dataset
from huggingface_hub import hf_hub_download


pytest.importorskip("llama_cpp", reason="requires the `gguf-llm` extra")

from paname.signal_extraction.model_wrappers.base import (  # noqa: E402
    DEFAULT_TEXT_SAMPLING,
    FinishReasons,
    TextSamplingParameters,
)

# pylint: disable=wrong-import-position
from paname.signal_extraction.model_wrappers.gguf_lm import GGUFModelWrapper  # noqa: E402


_TEST_MODEL = "QuantFactory/gpt2-GGUF"
_TEST_FILE = "gpt2.Q8_0.gguf"
_TEST_CTX = 1_024
_TEST_BATCH = 512
_TEST_THREADS = 1


pytestmark = pytest.mark.huggingface


@pytest.fixture(scope="session")
def gguf_model_path() -> str:
    return hf_hub_download(repo_id=_TEST_MODEL, filename=_TEST_FILE, revision="main")


@pytest.fixture(scope="session")
def gguf_model_wrapper(gguf_model_path) -> GGUFModelWrapper:
    return GGUFModelWrapper(
        model_path=gguf_model_path,
        n_ctx=_TEST_CTX,
        n_batch=_TEST_BATCH,
        n_threads=_TEST_THREADS,
    )


@pytest.fixture(scope="session")
def gguf_dataset() -> Dataset:
    return Dataset.from_dict(
        {
            "text": [
                "The mitochondrion is an organelle that",
                "In 1969, the Apollo 11 mission",
            ]
        }
    )


def test_generate_text(gguf_model_wrapper, gguf_dataset):
    first_text_sample = gguf_dataset[0]["text"]
    text_batch = {"text": [first_text_sample]}

    # Raise if num_samples>1 while greedy, at configuration time
    with pytest.raises(ValueError):
        TextSamplingParameters(num_samples=2, max_new_tokens=50, initial_temp=0, final_temp=0)

    # Normal case
    generated_batches, finish_reasons = gguf_model_wrapper.generate_text(
        text_batch, TextSamplingParameters(num_samples=2, max_new_tokens=50, initial_temp=1, final_temp=1)
    )
    assert len(generated_batches) == 1
    assert len(generated_batches[0]["text"]) == 2
    assert isinstance(generated_batches[0]["text"][0], str)
    assert len(generated_batches[0]["text"][0]) >= 1
    assert len(generated_batches[0]["text"][0]) <= 1000
    # One finish reason per generated row.
    assert len(finish_reasons) == 2
    assert all(isinstance(reason, FinishReasons) for reason in finish_reasons)


def test_get_causal_logprobs_topk_values(gguf_model_wrapper, gguf_dataset):
    """
    Top-k ids/logprobs must match a manual top-k of the log-softmax of the logits.
    """
    top_k = 3
    text = gguf_dataset[0]["text"]

    gguf_model_wrapper.llm.reset()
    topk = gguf_model_wrapper.get_causal_logprobs_topk({"text": [text]}, TextSamplingParameters(top_k=top_k))
    gguf_model_wrapper.llm.reset()
    logits = gguf_model_wrapper.get_causal_logits({"text": [text]})

    token_ids, logprobs = topk[0]
    seq_logits = np.asarray(logits[0], dtype=np.float64)
    n_positions = len(seq_logits) - 1
    assert token_ids.shape == (n_positions, top_k)
    assert logprobs.shape == (n_positions, top_k)
    # sorted by descending logprob
    assert (np.diff(logprobs, axis=1) <= 0).all()

    # Reference: log-softmax over the full vocabulary, then top-k per position
    position_logits = seq_logits[:n_positions]
    x_max = position_logits.max(axis=1, keepdims=True)
    exp = np.exp(position_logits - x_max)
    ref_logprobs = position_logits - (x_max + np.log(exp.sum(axis=1, keepdims=True)))

    # The returned values are the top-k values of each row (tie-robust check)
    row_topk = np.take_along_axis(ref_logprobs, np.argpartition(ref_logprobs, -top_k, axis=1)[:, -top_k:], axis=1)
    assert np.allclose(np.sort(logprobs, axis=1), np.sort(row_topk, axis=1), atol=1e-4)
    # Each returned token id carries its own true logprob
    for pos in range(n_positions):
        for j in range(top_k):
            assert np.allclose(logprobs[pos, j], ref_logprobs[pos, token_ids[pos, j]], atol=1e-4)


def test_get_causal_logprobs_topk_consistency(gguf_model_wrapper, gguf_dataset):
    """
    With the default sampling parameters, wherever the actually observed token
    falls in the top-k, its logprob must equal the value returned by
    get_causal_logprobs.
    """
    topk = gguf_model_wrapper.get_causal_logprobs_topk(gguf_dataset)
    actual_logprobs = gguf_model_wrapper.get_causal_logprobs(gguf_dataset)
    assert len(topk) == len(actual_logprobs) == len(gguf_dataset)

    n_ctx = gguf_model_wrapper.llm.n_ctx()
    for text, (token_ids, logprobs), actual in zip(gguf_dataset["text"], topk, actual_logprobs, strict=True):
        assert token_ids.shape[1] == DEFAULT_TEXT_SAMPLING.top_k
        assert logprobs.shape == token_ids.shape
        tokens = list(gguf_model_wrapper.llm.tokenize(text.encode(gguf_model_wrapper.encoding)))[:n_ctx]
        actual_ids = np.array(tokens[1:])
        assert len(actual) == len(actual_ids)
        for pos, actual_id in enumerate(actual_ids):
            hits = np.where(token_ids[pos] == actual_id)[0]
            if len(hits) > 0:
                assert np.allclose(logprobs[pos, hits[0]], actual[pos], atol=1e-6)


def test_get_causal_logprobs_topk_invalid_top_k(gguf_model_wrapper, gguf_dataset):
    with pytest.raises(ValueError):
        gguf_model_wrapper.get_causal_logprobs_topk(gguf_dataset, TextSamplingParameters(top_k=0))
    with pytest.raises(ValueError):
        TextSamplingParameters(top_k=-1)
