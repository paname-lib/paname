# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

from collections.abc import Mapping, Sequence

import numpy as np
from datasets import Dataset

from paname.typing import TextBatch


TOKEN_IDS_COLUMN = "input_ids"


def token_id_rows(batch: TextBatch) -> list[list[int]] | None:
    """Return the pre-tokenized rows of a batch, or None for a text batch.

    A batch is pre-tokenized when it has an ``input_ids`` column and no ``text``
    column: wrappers then feed these token IDs to the model verbatim (no special
    tokens added). ``text`` takes precedence so that datasets carrying both
    columns keep their text behaviour.

    Raises
    ------
    TypeError
        If a row of ``input_ids`` is empty or not a sequence of non-negative token IDs.
    """
    if isinstance(batch, Dataset):
        columns: Sequence[str] = batch.column_names
    elif isinstance(batch, Mapping):
        columns = list(batch.keys())
    else:
        return None
    if "text" in columns or TOKEN_IDS_COLUMN not in columns:
        return None
    rows = [list(row) for row in batch[TOKEN_IDS_COLUMN]]
    if not all(row and is_token_id_row(row) and min(row) >= 0 for row in rows):
        raise TypeError(f"batch[{TOKEN_IDS_COLUMN!r}] rows must be non-empty sequences of non-negative token IDs.")
    return [[int(token) for token in row] for row in rows]


def is_token_id_row(value: object) -> bool:
    """Whether a ``custom_preprocess_batch`` row is a token-ID sequence, rather than a text string.

    Wrappers whose ``custom_preprocess_batch`` hook may return either text rows or
    token-ID sequences (vLLM, OpenAI-compatible API) use this to pick the matching
    prompt path. Strings, bytes and other non-sequence values are text.
    """
    if isinstance(value, (str, bytes, bytearray, memoryview)) or not isinstance(value, Sequence):
        return False
    return all(isinstance(token, (int, np.integer)) and not isinstance(token, bool) for token in value)


def normalize_texts(batch: TextBatch | None) -> tuple[list[str], bool]:
    """Turn an optional batch, input of text generation into a concrete list of prompts to continue from.

    Returns
    -------
    (texts, unconditional)
        ``unconditional`` is True when ``batch is None``, in which case ``texts`` is
        empty and the backend seeds generation itself, cf ``resolve_seed_token_id``.

    Raises
    ------
    ValueError
        If ``batch["text"]`` is a bare string rather than a list of strings, or if a
        conditioned batch is empty or holds an empty string. Pass ``batch=None`` for
        unconditional generation instead.
    """
    if batch is None:
        return [], True
    if isinstance(batch["text"], str):
        raise ValueError("batch['text'] must be a list of strings; a bare string would be split into characters.")

    texts = list(batch["text"])
    if not texts:
        raise ValueError("batch['text'] is empty; pass batch=None for unconditional generation.")
    if any(len(text) == 0 for text in texts):
        raise ValueError(
            "All texts must be non-empty when conditioning on a batch; pass batch=None for unconditional generation."
        )
    return texts, False


def resolve_seed_token_id(bos_token_id: int | None, eos_token_id: int | None, token_source: str) -> int:
    """Token to seed unconditional generation with.
    - First try BOS
    - then EOS
    - if neither, raise.

    Raises
    ------
    ValueError
        If the vocabulary has neither token.
    """
    for token_id in (bos_token_id, eos_token_id):
        if token_id is not None and token_id >= 0:
            return token_id
    raise ValueError(
        f"Tokenizer {token_source} has neither a BOS nor an EOS token; "
        "unconditional generation is not possible with this model."
    )
