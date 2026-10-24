# SPDX-FileCopyrightText: 2026 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Unit tests for the token-ID batch preprocessing hook of the Hugging Face text helpers."""

import pytest

from paname.signal_extraction.model_wrappers.huggingface_text_utils import make_token_id_batch_preprocessor


class _StubTokenizer:
    """Tokenizer stub exposing only the attributes the preprocessing hook reads."""

    name_or_path = "stub-tokenizer"

    def __init__(self, pad_token_id: int | None = 0, eos_token_id: int | None = 2):
        self.pad_token_id = pad_token_id
        self.eos_token_id = eos_token_id


def test_preprocessor_pads_ragged_token_id_batch():
    preprocess = make_token_id_batch_preprocessor(_StubTokenizer(pad_token_id=0, eos_token_id=2), max_length=1024)

    result = preprocess({"text": [[1, 2, 3], [4, 5]]})

    assert result["input_ids"] == [[1, 2, 3], [4, 5, 0]]
    assert result["attention_mask"] == [[1, 1, 1], [1, 1, 0]]


def test_preprocessor_truncates_to_max_length():
    preprocess = make_token_id_batch_preprocessor(_StubTokenizer(), max_length=2)

    result = preprocess({"text": [[1, 2, 3, 4], [5, 6]]})

    assert result["input_ids"] == [[1, 2], [5, 6]]
    assert result["attention_mask"] == [[1, 1], [1, 1]]


def test_preprocessor_falls_back_to_eos_token():
    preprocess = make_token_id_batch_preprocessor(_StubTokenizer(pad_token_id=None, eos_token_id=2), max_length=10)

    result = preprocess({"text": [[1, 2], [3]]})

    assert result["input_ids"] == [[1, 2], [3, 2]]
    assert result["attention_mask"] == [[1, 1], [1, 0]]


def test_preprocessor_requires_a_pad_token():
    with pytest.raises(ValueError, match="neither a pad token nor an EOS token"):
        make_token_id_batch_preprocessor(_StubTokenizer(pad_token_id=None, eos_token_id=None), max_length=10)
