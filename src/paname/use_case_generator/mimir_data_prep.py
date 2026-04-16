# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""MIMIR-compatible dataset preparation for membership inference.

Implements the data filtering and splitting methodology from:
  Duan et al., "Do Membership Inference Attacks Work on Large Language Models?"
  https://arxiv.org/abs/2402.07841
  https://github.com/iamgroot42/mimir

Key steps to avoid biased MIA evaluation:
  1. Length filtering: keep texts with min_len..max_len whitespace tokens
  2. Truncation: trim to max_len words, ensure mask-tokenizable (<=512 BERT tokens)
  3. Deduplication: remove exact-duplicate truncated texts
  4. Optional n-gram overlap filtering: discard texts with high overlap between
     train/test to reduce contamination bias
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from nltk.tokenize import WhitespaceTokenizer

logger = logging.getLogger(__name__)


@dataclass
class MimirPrepConfig:
    """Configuration for MIMIR-style data preparation."""

    n_samples: int = 1000
    min_len: int = 100
    max_len: int = 200
    max_mask_tokens: int = 512
    seed: int = 42
    pile_subset: str | None = None
    """If set, only keep texts from this Pile subset (e.g. 'wikipedia_(en)', 'github')."""


@dataclass
class PreparedSplit:
    """A filtered, deduplicated set of texts ready for MIA."""

    texts: list[str]
    raw_texts: list[str]
    subset: str
    n_discarded_short: int = 0
    n_discarded_long_mask: int = 0
    n_discarded_duplicate: int = 0


def prepare_texts_from_jsonl(
    jsonl_path: str | Path,
    config: MimirPrepConfig,
    mask_tokenizer=None,
) -> dict[str, PreparedSplit]:
    """Process a JSONL file (Pile format) into filtered, deduplicated text splits.

    Each line should have {"text": "...", "meta": {"pile_set_name": "..."}} format.

    Parameters
    ----------
    jsonl_path : path
        Path to a .jsonl file in Pile format.
    config : MimirPrepConfig
        Filtering parameters.
    mask_tokenizer : optional
        A HuggingFace tokenizer for checking mask-model length constraint.
        If None, uses ``bert-base-uncased``.

    Returns
    -------
    dict[str, PreparedSplit]
        Mapping from subset name to prepared split.
    """
    if mask_tokenizer is None:
        mask_tokenizer = _get_default_mask_tokenizer()

    ws_tokenizer = WhitespaceTokenizer()

    # Read all data
    logger.info(f"Reading {jsonl_path}...")
    with open(jsonl_path) as f:
        data = [json.loads(line) for line in f]
    logger.info(f"Loaded {len(data)} records")

    # Group by subset
    from collections import defaultdict
    subset_samples: dict[str, list[dict]] = defaultdict(list)
    for dp in data:
        if config.pile_subset is not None:
            subset = config.pile_subset
        elif "meta" in dp:
            subset = dp["meta"]["pile_set_name"].replace(" ", "_").replace("-", "_").lower()
        else:
            subset = "unknown"

        text = dp["text"]
        tokenized = text.split()
        if len(tokenized) >= config.min_len:
            dp["raw"] = text
            subset_samples[subset].append(dp)

    results: dict[str, PreparedSplit] = {}
    rng = np.random.RandomState(config.seed)

    for subset, samples in subset_samples.items():
        logger.info(f"Processing subset '{subset}': {len(samples)} candidates")
        rng.shuffle(samples)

        truncated_texts: list[str] = []
        raw_texts: list[str] = []
        unique_texts: set[str] = set()
        n_short = 0
        n_long_mask = 0
        n_dup = 0

        for sample in samples:
            text = sample["raw"]
            spans = list(ws_tokenizer.span_tokenize(text))

            if len(spans) < config.min_len:
                n_short += 1
                continue

            last_span = spans[min(config.max_len, len(spans)) - 1]
            trunc_text = text[: last_span[1]]

            mask_tokens = mask_tokenizer(trunc_text)["input_ids"]
            if len(mask_tokens) > config.max_mask_tokens:
                n_long_mask += 1
                continue

            if trunc_text in unique_texts:
                n_dup += 1
                continue

            truncated_texts.append(trunc_text)
            raw_texts.append(text)
            unique_texts.add(trunc_text)

            if len(truncated_texts) >= config.n_samples:
                break

        logger.info(
            f"  '{subset}': {len(truncated_texts)} selected, "
            f"{n_short} too short, {n_long_mask} too long for mask model, {n_dup} duplicates"
        )
        results[subset] = PreparedSplit(
            texts=truncated_texts,
            raw_texts=raw_texts,
            subset=subset,
            n_discarded_short=n_short,
            n_discarded_long_mask=n_long_mask,
            n_discarded_duplicate=n_dup,
        )

    return results


def prepare_texts_from_hf_streaming(
    dataset_id: str,
    split: str,
    config: MimirPrepConfig,
    text_column: str = "text",
    mask_tokenizer=None,
) -> PreparedSplit:
    """Process a HuggingFace dataset (streaming) with MIMIR-style filtering.

    Works with datasets that can't be fully downloaded (like The Pile).
    Streams records and applies length filtering, truncation, and deduplication.

    Parameters
    ----------
    dataset_id : str
        HuggingFace dataset identifier (e.g. "monology/pile-uncopyrighted").
    split : str
        Dataset split to stream (e.g. "train", "test", "validation").
    config : MimirPrepConfig
        Filtering parameters.
    text_column : str
        Name of the text column in the dataset.
    mask_tokenizer : optional
        HuggingFace tokenizer for mask-model length constraint.

    Returns
    -------
    PreparedSplit
        Filtered, deduplicated texts.
    """
    from datasets import load_dataset

    if mask_tokenizer is None:
        mask_tokenizer = _get_default_mask_tokenizer()

    ws_tokenizer = WhitespaceTokenizer()

    logger.info(f"Streaming {dataset_id} split={split}...")
    ds = load_dataset(dataset_id, split=split, streaming=True)

    truncated_texts: list[str] = []
    raw_texts: list[str] = []
    unique_texts: set[str] = set()
    n_short = 0
    n_long_mask = 0
    n_dup = 0
    n_scanned = 0
    subset_name = config.pile_subset or "all"

    for row in ds:
        n_scanned += 1
        text = row[text_column].strip()

        # Optional subset filtering
        if config.pile_subset and "meta" in row:
            row_subset = row["meta"]["pile_set_name"].replace(" ", "_").replace("-", "_").lower()
            if row_subset != config.pile_subset:
                continue

        spans = list(ws_tokenizer.span_tokenize(text))

        if len(spans) < config.min_len:
            n_short += 1
            continue

        last_span = spans[min(config.max_len, len(spans)) - 1]
        trunc_text = text[: last_span[1]]

        mask_tokens = mask_tokenizer(trunc_text)["input_ids"]
        if len(mask_tokens) > config.max_mask_tokens:
            n_long_mask += 1
            continue

        if trunc_text in unique_texts:
            n_dup += 1
            continue

        truncated_texts.append(trunc_text)
        raw_texts.append(text)
        unique_texts.add(trunc_text)

        if len(truncated_texts) >= config.n_samples:
            break

    logger.info(
        f"Scanned {n_scanned} records from {dataset_id}/{split}, selected {len(truncated_texts)}, "
        f"{n_short} too short, {n_long_mask} too long for mask model, {n_dup} duplicates"
    )

    return PreparedSplit(
        texts=truncated_texts,
        raw_texts=raw_texts,
        subset=subset_name,
        n_discarded_short=n_short,
        n_discarded_long_mask=n_long_mask,
        n_discarded_duplicate=n_dup,
    )


def _get_default_mask_tokenizer():
    """Load the default BERT tokenizer used for mask-model length checking."""
    from transformers import BertTokenizerFast

    return BertTokenizerFast.from_pretrained("bert-base-uncased")
