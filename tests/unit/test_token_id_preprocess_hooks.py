# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Token-ID custom_preprocess_batch hook paths: row classification and the online API wrapper."""

import numpy as np

from paname.signal_extraction.model_wrappers.online_api_lm import OpenAICompatibleLLMWrapper
from paname.signal_extraction.model_wrappers.text_generation_utils import is_token_id_row


class TestIsTokenIdRow:
    def test_token_id_sequences_are_detected(self):
        assert is_token_id_row([1, 2, 3])
        assert is_token_id_row([np.int64(1), np.int32(2)])

    def test_strings_and_bytes_are_text(self):
        assert not is_token_id_row("1 2 3")
        assert not is_token_id_row(b"1 2 3")
        assert not is_token_id_row("")

    def test_non_sequences_are_text(self):
        assert not is_token_id_row(42)
        assert not is_token_id_row(None)

    def test_rows_with_non_integer_entries_are_text(self):
        assert not is_token_id_row([1, "a"])
        assert not is_token_id_row([True, False])  # bools are not token ids
        assert not is_token_id_row([1.0, 2.0])


def _make_online_api_wrapper(**overrides) -> OpenAICompatibleLLMWrapper:
    """Bare instance for preprocessing tests (the real __init__ connects to a server)."""
    wrapper = OpenAICompatibleLLMWrapper.__new__(OpenAICompatibleLLMWrapper)
    wrapper.model = "test-model"
    wrapper.model_max_length = 10
    wrapper.handling_long_prompts = "no_handling"
    wrapper.custom_preprocess_batch = None
    for key, value in overrides.items():
        setattr(wrapper, key, value)
    return wrapper


class TestOnlineApiTokenIdPreprocessing:
    def test_token_id_hook_rows_pass_through_without_truncation(self):
        wrapper = _make_online_api_wrapper(
            custom_preprocess_batch=lambda batch: [[int(x) for x in row] for row in batch["text"]]
        )
        assert wrapper._preprocess_batch({"text": [[1, 2, 3], [4]]}) == [[1, 2, 3], [4]]

    def test_token_id_hook_rows_are_truncated_to_the_model_budget(self):
        wrapper = _make_online_api_wrapper(
            model_max_length=10,
            handling_long_prompts="truncation_w_tokenizer",
            custom_preprocess_batch=lambda batch: [[int(x) for x in row] for row in batch["text"]],
        )
        assert wrapper._preprocess_batch({"text": [list(range(15)), [7, 8]]}) == [list(range(9)), [7, 8]]

    def test_text_hook_rows_keep_the_text_path(self):
        wrapper = _make_online_api_wrapper(custom_preprocess_batch=lambda batch: ["hello", "world"])
        assert wrapper._preprocess_batch({"text": ["ignored"]}) == ["hello", "world"]

    def test_default_path_still_normalizes_the_text_column(self):
        wrapper = _make_online_api_wrapper()
        assert wrapper._preprocess_batch({"text": ["a", ""]}) == ["a", " "]
