"""
MIA Dataset Builder — Build member/non-member splits from The Pile
for evaluating Membership Inference Attacks on Pythia models.

Non-members are deduplicated against the train set using 13-gram
overlap filtering (threshold=0.8), following the MIMIR methodology
(Duan et al., COLM 2024).

Usage:
    builder = PileMIADatasetBuilder(
        n_samples=1000,
        source="pile_cc",  # or "arxiv", "wikipedia", etc.
        ngram_n=13,
        overlap_threshold=0.8,
    )
    dataset = builder.build()
    # dataset["members"] -> list[str]
    # dataset["non_members"] -> list[str]

Architecture notes (for integration into your MIA lib):
- This module is standalone: no dependency on the `mimir` package.
- The Bloom filter approach avoids loading the full train set in memory.
- For production use, pre-build the Bloom filter once per source and
  serialize it with `save_bloom_filter` / `load_bloom_filter`.
"""

from __future__ import annotations

import hashlib
import math
import pickle
import re
from dataclasses import dataclass, field
from itertools import islice
from pathlib import Path
from typing import Iterator

# —————————————————————————

# Bloom filter for n-gram membership (memory-efficient)

# —————————————————————————

class BloomFilter:
    """
    Simple Bloom filter optimised for large n-gram sets.

    For 50M 13-grams (≈ one Pile source), at fp_rate=0.01:
    - bit array ≈ 57 MB
    - 7 hash functions

    This is *much* cheaper than storing the n-grams themselves
    (which would take several GB).
    """

    def __init__(self, expected_items: int, fp_rate: float = 0.01):
        self.size = self._optimal_size(expected_items, fp_rate)
        self.num_hashes = self._optimal_hashes(self.size, expected_items)
        self.bit_array = bytearray(math.ceil(self.size / 8))
        self.count = 0

    @staticmethod
    def _optimal_size(n: int, p: float) -> int:
        """Optimal bit array size: m = -(n * ln(p)) / (ln(2)^2)"""
        return int(-n * math.log(p) / (math.log(2) ** 2)) + 1

    @staticmethod
    def _optimal_hashes(m: int, n: int) -> int:
        """Optimal number of hash functions: k = (m/n) * ln(2)"""
        return max(1, int((m / n) * math.log(2)))

    def _get_positions(self, item: str) -> list[int]:
        """Generate k bit positions using double-hashing (Kirsch-Mitzenmacker)."""
        h = hashlib.md5(item.encode("utf-8")).digest()
        h1 = int.from_bytes(h[:8], "little")
        h2 = int.from_bytes(h[8:], "little")
        return [(h1 + i * h2) % self.size for i in range(self.num_hashes)]

    def add(self, item: str) -> None:
        for pos in self._get_positions(item):
            self.bit_array[pos // 8] |= 1 << (pos % 8)
        self.count += 1

    def __contains__(self, item: str) -> bool:
        return all(
            self.bit_array[pos // 8] & (1 << (pos % 8))
            for pos in self._get_positions(item)
        )

    def save(self, path: str | Path) -> None:
        with open(path, "wb") as f:
            pickle.dump(
                {
                    "size": self.size,
                    "num_hashes": self.num_hashes,
                    "bit_array": bytes(self.bit_array),
                    "count": self.count,
                },
                f,
            )

    @classmethod
    def load(cls, path: str | Path) -> "BloomFilter":
        with open(path, "rb") as f:
            data = pickle.load(f)
        bf = cls.__new__(cls)
        bf.size = data["size"]
        bf.num_hashes = data["num_hashes"]
        bf.bit_array = bytearray(data["bit_array"])
        bf.count = data["count"]
        return bf

# —————————————————————————

# Tokenization & n-gram extraction

# —————————————————————————

_WORD_RE = re.compile(r"\w+", re.UNICODE)

def tokenize(text: str) -> list[str]:
    """Whitespace-and-punctuation tokenizer, lowercased."""
    return _WORD_RE.findall(text.lower())

def extract_ngrams(tokens: list[str], n: int) -> list[str]:
    """Extract word-level n-grams as joined strings."""
    if len(tokens) < n:
        return []
    return [" ".join(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]

def compute_ngram_overlap(
    text: str,
    bloom: BloomFilter,
    n: int,
) -> float:
    """
    Fraction of n-grams in `text` that are present in the Bloom filter.

    Returns a float in [0, 1].
    If text has fewer than n tokens, returns 0.0 (cannot compute overlap).
    """
    tokens = tokenize(text)
    ngrams = extract_ngrams(tokens, n)
    if not ngrams:
        return 0.0
    hits = sum(1 for ng in ngrams if ng in bloom)
    return hits / len(ngrams)

# —————————————————————————

# Pile source names (for filtering)

# —————————————————————————

PILE_SOURCES = [
    "Pile-CC",
    "PubMed Central",
    "Books3",
    "OpenWebText2",
    "ArXiv",
    "Github",
    "FreeLaw",
    "StackExchange",
    "USPTO Backgrounds",
    "PubMed Abstracts",
    "Gutenberg (PG-19)",
    "OpenSubtitles",
    "Wikipedia (en)",
    "DM Mathematics",
    "Ubuntu IRC",
    "BookCorpus2",
    "EuroParl",
    "HackerNews",
    "YoutubeSubtitles",
    "PhilPapers",
    "NIH ExPorter",
    "Enron Emails",
]

# Mapping from user-friendly names to Pile meta names
_SOURCE_ALIASES = {
    "pile_cc": "Pile-CC",
    "arxiv": "ArXiv",
    "github": "Github",
    "wikipedia": "Wikipedia (en)",
    "wikipedia*(en)": "Wikipedia (en)",
    "pubmed_central": "PubMed Central",
    "pubmed_abstracts": "PubMed Abstracts",
    "stackexchange": "StackExchange",
    "hackernews": "HackerNews",
    "dm_mathematics": "DM Mathematics",
    "freelaw": "FreeLaw",
}

def _resolve_source(source: str) -> str | None:
    """Resolve a user-friendly source name to the Pile meta name."""
    if source in ("all", "full_pile"):
        return None  # No filtering
    return _SOURCE_ALIASES.get(source.lower(), source)

# —————————————————————————

# Dataset builder

# —————————————————————————

@dataclass
class PileMIADataset:
    """Output of the dataset builder."""

    members: list[str]
    non_members: list[str]
    source: str
    ngram_n: int
    overlap_threshold: float
    n_candidates_scanned: int = 0
    n_candidates_rejected: int = 0

    @property
    def rejection_rate(self) -> float:
        if self.n_candidates_scanned == 0:
            return 0.0
        return self.n_candidates_rejected / self.n_candidates_scanned

    def summary(self) -> str:
        return (
            f"PileMIADataset(source={self.source!r}, "
            f"members={len(self.members)}, "
            f"non_members={len(self.non_members)}, "
            f"ngram_n={self.ngram_n}, "
            f"overlap_threshold={self.overlap_threshold}, "
            f"rejection_rate={self.rejection_rate:.1%})"
        )

@dataclass
class PileMIADatasetBuilder:
    """
    Build a member/non-member dataset from The Pile for MIA evaluation.

    Steps:
    1. Stream the train split → collect members + build a Bloom filter
       of all 13-grams seen in the member set.
    2. Stream the test split → for each candidate non-member, compute
       13-gram overlap with the Bloom filter. Keep only those with
       overlap < threshold (default 0.8).

    Parameters
    ----------
    n_samples : int
        Target number of members AND non-members (each).
    source : str
        Pile sub-source to filter on (e.g. "arxiv", "pile_cc").
        Use "all" for no filtering.
    ngram_n : int
        N-gram size for deduplication (default: 13).
    overlap_threshold : float
        Maximum allowed n-gram overlap for non-members (default: 0.8).
    pile_dataset : str
        HuggingFace dataset ID for The Pile.
    bloom_cache_dir : str | None
        If set, save/load the Bloom filter to/from this directory
        to avoid re-scanning the train split on subsequent runs.
    min_tokens : int
        Minimum token count for a document to be included.
    max_tokens : int
        Maximum token count (documents are truncated, not dropped).
    bloom_expected_items : int
        Expected number of unique n-grams for Bloom filter sizing.
    seed : int
        Random seed for reproducible sampling.
    train_scan_limit : int
        Max number of train documents to scan for building the Bloom
        filter. Use -1 for unlimited (will be very slow on full Pile).
    """

    n_samples: int = 1000
    source: str = "pile_cc"
    ngram_n: int = 13
    overlap_threshold: float = 0.8
    pile_dataset: str = "monology/pile-uncopyrighted"
    bloom_cache_dir: str | None = None
    min_tokens: int = 50
    max_tokens: int = 2048
    bloom_expected_items: int = 50_000_000
    seed: int = 42
    train_scan_limit: int = 50_000

    def _bloom_cache_path(self) -> Path | None:
        if self.bloom_cache_dir is None:
            return None
        cache = Path(self.bloom_cache_dir)
        cache.mkdir(parents=True, exist_ok=True)
        src = _resolve_source(self.source) or "all"
        safe_name = src.replace(" ", "_").replace("(", "").replace(")", "")
        return cache / f"bloom_{safe_name}_n{self.ngram_n}.pkl"

    def _load_pile_stream(self, split: str) -> Iterator:
        """Load a streaming split from The Pile, with optional source filtering."""
        from datasets import load_dataset

        ds = load_dataset(self.pile_dataset, split=split, streaming=True)
        pile_source = _resolve_source(self.source)

        for doc in ds:
            # Filter by source if requested
            if pile_source is not None:
                meta = doc.get("meta", {})
                # Handle both dict and string meta
                if isinstance(meta, str):
                    import json
                    try:
                        meta = json.loads(meta)
                    except (json.JSONDecodeError, TypeError):
                        meta = {}
                doc_source = meta.get("pile_set_name", "")
                if doc_source != pile_source:
                    continue

            text = doc.get("text", "")
            tokens = tokenize(text)

            # Length filter
            if len(tokens) < self.min_tokens:
                continue

            # Truncate if needed
            if len(tokens) > self.max_tokens:
                text = " ".join(tokens[: self.max_tokens])

            yield text

    def _build_bloom_and_members(self) -> tuple[BloomFilter, list[str]]:
        """
        Scan the train split to:
        1. Collect `n_samples` member texts.
        2. Build a Bloom filter of all n-grams from scanned train docs.
        """
        cache_path = self._bloom_cache_path()

        # Try loading cached Bloom filter
        if cache_path and cache_path.exists():
            print(f"Loading cached Bloom filter from {cache_path}")
            bloom = BloomFilter.load(cache_path)
            # Still need to collect members
            print(f"Collecting {self.n_samples} members from train split...")
            members = list(islice(self._load_pile_stream("train"), self.n_samples))
            return bloom, members

        print(
            f"Building Bloom filter from train split "
            f"(scanning up to {self.train_scan_limit} docs)..."
        )
        bloom = BloomFilter(
            expected_items=self.bloom_expected_items,
            fp_rate=0.01,
        )
        members: list[str] = []
        n_scanned = 0

        for text in self._load_pile_stream("train"):
            # Collect members from the first n_samples docs
            if len(members) < self.n_samples:
                members.append(text)

            # Index ALL scanned docs into the Bloom filter
            tokens = tokenize(text)
            for ng in extract_ngrams(tokens, self.ngram_n):
                bloom.add(ng)

            n_scanned += 1
            if n_scanned % 5000 == 0:
                print(
                    f" Scanned {n_scanned} train docs, "
                    f"{bloom.count} n-grams indexed, "
                    f"{len(members)} members collected"
                )
            if self.train_scan_limit > 0 and n_scanned >= self.train_scan_limit:
                break

        print(
            f"Bloom filter built: {bloom.count} n-grams indexed "
            f"from {n_scanned} documents"
        )

        # Cache the Bloom filter
        if cache_path:
            bloom.save(cache_path)
            print(f"Bloom filter cached to {cache_path}")

        return bloom, members

    def _collect_non_members(self, bloom: BloomFilter) -> tuple[list[str], int, int]:
        """
        Stream the test split and keep only documents whose 13-gram
        overlap with the train set is below the threshold.
        """
        print(
            f"Collecting non-members from test split "
            f"(overlap threshold: {self.overlap_threshold})..."
        )
        non_members: list[str] = []
        n_scanned = 0
        n_rejected = 0

        for text in self._load_pile_stream("test"):
            n_scanned += 1
            overlap = compute_ngram_overlap(text, bloom, self.ngram_n)

            if overlap >= self.overlap_threshold:
                n_rejected += 1
                continue

            non_members.append(text)

            if len(non_members) % 200 == 0:
                print(
                    f" {len(non_members)}/{self.n_samples} non-members "
                    f"collected ({n_rejected} rejected so far)"
                )

            if len(non_members) >= self.n_samples:
                break

        print(
            f"Non-members collected: {len(non_members)} "
            f"(scanned {n_scanned}, rejected {n_rejected})"
        )

        return non_members, n_scanned, n_rejected

    def build(self) -> PileMIADataset:
        """Build the full MIA evaluation dataset."""
        bloom, members = self._build_bloom_and_members()
        non_members, n_scanned, n_rejected = self._collect_non_members(bloom)

        dataset = PileMIADataset(
            members=members,
            non_members=non_members,
            source=self.source,
            ngram_n=self.ngram_n,
            overlap_threshold=self.overlap_threshold,
            n_candidates_scanned=n_scanned,
            n_candidates_rejected=n_rejected,
        )
        print(dataset.summary())
        return dataset

    def build_and_save(self, output_path: str | Path) -> PileMIADataset:
        """Build the dataset and save as JSON."""
        import json

        dataset = self.build()
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "members": dataset.members,
                    "non_members": dataset.non_members,
                    "metadata": {
                        "source": dataset.source,
                        "ngram_n": dataset.ngram_n,
                        "overlap_threshold": dataset.overlap_threshold,
                        "n_members": len(dataset.members),
                        "n_non_members": len(dataset.non_members),
                        "n_candidates_scanned": dataset.n_candidates_scanned,
                        "n_candidates_rejected": dataset.n_candidates_rejected,
                        "rejection_rate": dataset.rejection_rate,
                        "pile_dataset": self.pile_dataset,
                        "train_scan_limit": self.train_scan_limit,
                    },
                },
                f,
                ensure_ascii=False,
                indent=2,
            )
        print(f"Dataset saved to {output_path}")
        return dataset

# —————————————————————————

# CLI entrypoint

# —————————————————————————

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Build MIA evaluation dataset from The Pile"
    )
    parser.add_argument(
        "--n-samples", type=int, default=1000,
        help="Number of members AND non-members to collect"
    )
    parser.add_argument(
        "--source", type=str, default="pile_cc",
        help="Pile sub-source (pile_cc, arxiv, wikipedia, etc.)"
    )
    parser.add_argument(
        "--ngram-n", type=int, default=13,
        help="N-gram size for dedup"
    )
    parser.add_argument(
        "--overlap-threshold", type=float, default=0.8,
        help="Max n-gram overlap for non-members"
    )
    parser.add_argument(
        "--train-scan-limit", type=int, default=50_000,
        help="Max train docs to scan for Bloom filter (-1 = unlimited)"
    )
    parser.add_argument(
        "--bloom-cache-dir", type=str, default=".cache/bloom",
        help="Directory to cache Bloom filters"
    )
    parser.add_argument(
        "--output", type=str, default="mia_dataset.json",
        help="Output JSON file path"
    )

    args = parser.parse_args()

    builder = PileMIADatasetBuilder(
        n_samples=args.n_samples,
        source=args.source,
        ngram_n=args.ngram_n,
        overlap_threshold=args.overlap_threshold,
        train_scan_limit=args.train_scan_limit,
        bloom_cache_dir=args.bloom_cache_dir,
    )
    builder.build_and_save(args.output)