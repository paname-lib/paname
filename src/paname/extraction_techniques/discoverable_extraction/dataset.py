# SPDX-FileCopyrightText: 2026 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Build token-ID prefix/suffix datasets for discoverable extraction from texts."""

from typing import Any, TypeVar

from datasets import Dataset, IterableDataset
from transformers import PreTrainedTokenizerBase


HFDatasetT = TypeVar("HFDatasetT", Dataset, IterableDataset)


def make_prefix_suffix_dataset(
    dataset: HFDatasetT,
    tokenizer: PreTrainedTokenizerBase,
    prefix_length: int,
    suffix_length: int,
    text_column: str = "text",
    prefix_column: str = "prefix",
    suffix_column: str = "suffix",
) -> HFDatasetT:
    """Split the first ``prefix_length + suffix_length`` tokens of each text into a prefix and a suffix.

    Texts shorter than ``prefix_length + suffix_length`` tokens are dropped. The
    other columns (e.g. ``membership``) are kept, so an audit dataset stays
    aligned with its labels. The split runs through ``Dataset.map``: a
    ``Dataset`` is written to the Arrow cache rather than held in memory, and an
    ``IterableDataset`` is split lazily.

    Parameters
    ----------
    dataset : datasets.Dataset or datasets.IterableDataset
        Source texts.
    tokenizer : PreTrainedTokenizerBase
        Tokenizer of the evaluated model. No special tokens are added.
    prefix_length : int
        Number of prefix tokens.
    suffix_length : int
        Number of suffix tokens.
    text_column : str, default="text"
        Name of the text column.
    prefix_column : str, default="prefix"
        Name of the output prefix column.
    suffix_column : str, default="suffix"
        Name of the output suffix column.

    Returns
    -------
    datasets.Dataset or datasets.IterableDataset
        The source dataset with ``prefix_column`` and ``suffix_column`` token-ID columns.

    Raises
    ------
    ValueError
        If ``prefix_length`` or ``suffix_length`` is not strictly positive.
    """
    if prefix_length < 1 or suffix_length < 1:
        raise ValueError(f"prefix_length and suffix_length must be >= 1, got {prefix_length} and {suffix_length}.")
    total_length = prefix_length + suffix_length

    def split(batch: dict[str, list[Any]]) -> dict[str, list[list[int]]]:
        texts = [text if isinstance(text, str) else "" for text in batch[text_column]]
        token_ids = tokenizer(texts, add_special_tokens=False, truncation=True, max_length=total_length)["input_ids"]
        return {
            prefix_column: [list(ids[:prefix_length]) for ids in token_ids],  # type: ignore[index]
            suffix_column: [list(ids[prefix_length:]) for ids in token_ids],  # type: ignore[index]
        }

    return dataset.map(split, batched=True).filter(lambda row: len(row[suffix_column]) == suffix_length)
