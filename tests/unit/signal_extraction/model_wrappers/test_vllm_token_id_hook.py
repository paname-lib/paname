# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Token-ID custom_preprocess_batch path of the vLLM wrapper (no engine, no server)."""

import pytest


pytest.importorskip("vllm", reason="requires the `vllm-llm` extra")

# pylint: disable=wrong-import-position
from vllm.inputs import TokensPrompt  # noqa: E402  # pyright: ignore[reportMissingImports]

from paname.signal_extraction.model_wrappers.vllm_offline_lm import VllmModelWrapper  # noqa: E402


def _make_wrapper(custom_preprocess_batch) -> VllmModelWrapper:
    """Bare instance for preprocessing tests (the real __init__ starts an LLM engine)."""
    wrapper = VllmModelWrapper.__new__(VllmModelWrapper)
    wrapper.custom_preprocess_batch = custom_preprocess_batch
    wrapper.model_max_length = 1024
    wrapper.handling_long_prompts = "truncation_w_tokenizer"
    return wrapper


def test_token_id_hook_rows_become_tokens_prompts():
    wrapper = _make_wrapper(lambda batch: [[int(x) for x in row] for row in batch["text"]])
    prompts = wrapper._preprocess_batch({"text": [[1, 2, 3], [4, 5]]})
    assert prompts == [TokensPrompt(prompt_token_ids=[1, 2, 3]), TokensPrompt(prompt_token_ids=[4, 5])]


def test_token_id_hook_rows_cast_int_elements():
    wrapper = _make_wrapper(lambda batch: [[int(row[0]), int(row[1])] for row in batch["text"]])
    prompts = wrapper._preprocess_batch({"text": [[1.0, 2.0], [3.0, 4.0]]})
    assert prompts == [TokensPrompt(prompt_token_ids=[1, 2]), TokensPrompt(prompt_token_ids=[3, 4])]


def test_text_hook_rows_pass_through_unchanged():
    wrapper = _make_wrapper(lambda batch: ["hello", "world"])
    assert wrapper._preprocess_batch({"text": ["ignored"]}) == ["hello", "world"]
