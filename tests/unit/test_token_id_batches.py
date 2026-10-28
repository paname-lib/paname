# SPDX-FileCopyrightText: 2026 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Unit tests for pre-tokenized ``input_ids`` batches shared by the language model wrappers."""

import numpy as np
import pytest
from datasets import Dataset

from paname.signal_extraction.model_wrappers.huggingface_text_utils import pad_token_id_rows, resolve_padding_token_id
from paname.signal_extraction.model_wrappers.text_generation_utils import token_id_rows


class _StubTokenizer:
    """Tokenizer stub exposing only the attributes the padding helpers read."""

    name_or_path = "stub-tokenizer"

    def __init__(self, pad_token_id: int | None = 0, eos_token_id: int | None = 2):
        self.pad_token_id = pad_token_id
        self.eos_token_id = eos_token_id


## ---------------------------------------------------------
## token_id_rows
## ---------------------------------------------------------


def test_token_id_rows_reads_input_ids_batches():
    assert token_id_rows({"input_ids": [[1, 2], np.array([3])]}) == [[1, 2], [3]]
    assert token_id_rows(Dataset.from_dict({"input_ids": [[1, 2], [3]]})) == [[1, 2], [3]]


def test_token_id_rows_returns_none_for_text_batches():
    assert token_id_rows({"text": ["a b"]}) is None
    # `text` takes precedence over `input_ids`: tokenized text datasets keep their text behaviour.
    assert token_id_rows({"text": ["a b"], "input_ids": [[1, 2]]}) is None


@pytest.mark.parametrize("rows", [[[]], [["a"]], [[-1]], ["ab"]], ids=["empty", "string-token", "negative", "string"])
def test_token_id_rows_rejects_invalid_rows(rows):
    with pytest.raises(TypeError, match="non-empty sequences of non-negative token IDs"):
        token_id_rows({"input_ids": rows})


## ---------------------------------------------------------
## Hugging Face padding
## ---------------------------------------------------------


def test_pad_token_id_rows_right_pads_ragged_rows():
    result = pad_token_id_rows([[1, 2, 3], [4, 5]], pad_token_id=0, max_length=1024)

    assert result["input_ids"] == [[1, 2, 3], [4, 5, 0]]
    assert result["attention_mask"] == [[1, 1, 1], [1, 1, 0]]
    assert result["labels"] == [[1, 2, 3], [4, 5, -100]]


def test_pad_token_id_rows_truncates_to_max_length():
    result = pad_token_id_rows([[1, 2, 3, 4], [5, 6]], pad_token_id=0, max_length=2)

    assert result["input_ids"] == [[1, 2], [5, 6]]
    assert result["attention_mask"] == [[1, 1], [1, 1]]


def test_pad_token_id_rows_keeps_real_tokens_equal_to_pad_in_labels():
    # EOS used as pad: a real EOS token still counts in the loss, only padding is masked.
    result = pad_token_id_rows([[1, 2], [3]], pad_token_id=2, max_length=10)

    assert result["input_ids"] == [[1, 2], [3, 2]]
    assert result["labels"] == [[1, 2], [3, -100]]


def test_resolve_padding_token_id_falls_back_to_eos_token():
    assert resolve_padding_token_id(_StubTokenizer(pad_token_id=0, eos_token_id=2)) == 0
    assert resolve_padding_token_id(_StubTokenizer(pad_token_id=None, eos_token_id=2)) == 2


def test_resolve_padding_token_id_requires_a_pad_token():
    with pytest.raises(ValueError, match="neither a pad token nor an EOS token"):
        resolve_padding_token_id(_StubTokenizer(pad_token_id=None, eos_token_id=None))
