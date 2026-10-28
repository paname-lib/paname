# SPDX-FileCopyrightText: 2026 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Preprocessing utilities for Hugging Face text model wrappers."""

from typing import Protocol

from transformers import BatchEncoding


class _TokenIdPaddingTokenizer(Protocol):
    """Structural type of the tokenizer attributes read to pad token-ID batches."""

    pad_token_id: int | None
    eos_token_id: int | None
    name_or_path: str


def resolve_padding_token_id(tokenizer: _TokenIdPaddingTokenizer) -> int:
    """Return the tokenizer's pad token, or its EOS token as a fallback.

    Raises
    ------
    ValueError
        If the tokenizer has neither a pad token nor an EOS token.
    """
    if tokenizer.pad_token_id is not None:
        return tokenizer.pad_token_id
    if tokenizer.eos_token_id is not None:
        return tokenizer.eos_token_id
    raise ValueError(
        f"Tokenizer {tokenizer.name_or_path!r} has neither a pad token nor an EOS token to pad token-ID batches."
    )


def pad_token_id_rows(rows: list[list[int]], pad_token_id: int, max_length: int) -> BatchEncoding:
    """Right-truncate token-ID rows to ``max_length`` and right-pad them to the longest row.

    Mirrors the wrapper's text path (``truncation=True, padding=True, max_length=...``).
    Labels are the input IDs with padding positions set to -100, so real tokens equal
    to the pad token (e.g. EOS used as pad) still count in the loss.

    Parameters
    ----------
    rows : list[list[int]]
        Non-empty token-ID sequences.
    pad_token_id : int
        Token ID used to pad the shorter rows.
    max_length : int
        The wrapper context length each row is right-truncated to.

    Returns
    -------
    BatchEncoding
        ``input_ids``, ``attention_mask`` and ``labels``, as lists.
    """
    sequences = [row[:max_length] for row in rows]
    batch_length = max(len(sequence) for sequence in sequences)
    padding = [batch_length - len(sequence) for sequence in sequences]
    return BatchEncoding(
        data={
            "input_ids": [sequence + [pad_token_id] * pad for sequence, pad in zip(sequences, padding, strict=True)],
            "attention_mask": [
                [1] * len(sequence) + [0] * pad for sequence, pad in zip(sequences, padding, strict=True)
            ],
            "labels": [sequence + [-100] * pad for sequence, pad in zip(sequences, padding, strict=True)],
        }
    )
