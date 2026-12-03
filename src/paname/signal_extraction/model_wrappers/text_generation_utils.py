# SPDX-FileCopyrightText: 2026 PANAME Consortium (ANSSI, CNIL, Inria and PEReN)
#
# SPDX-License-Identifier: MIT

"""Shared helpers for text-generation model wrappers.

This module provides small utilities reused across the text-generation wrappers
(Hugging Face, GGUF, vLLM, OpenAI-compatible API): deciding whether a batch row
is a token-ID sequence or a text string, normalizing a batch into a concrete
list of prompts, and choosing the token to seed unconditional generation with.
"""

from collections.abc import Sequence

import numpy as np

from paname.typing import TextBatch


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
