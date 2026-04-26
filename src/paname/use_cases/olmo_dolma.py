# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""OLMo + Dolma use cases.

Members are sampled from `allenai/dolma` (training corpus). Non-members are
sampled from `allenai/paloma`, AllenAI's perplexity-evaluation suite that
includes uniform held-out samples drawn from Dolma itself ("Dolma uniform
sample", "Dolma 100 Subreddits", "Dolma 100 Programming Languages" — see
Dolma paper §D.2). Because Paloma's Dolma subsets are random samples from the
same generating process as Dolma-train and were explicitly excluded from
training, they are IID with the training distribution by construction.

This avoids two biases that other MIA setups suffer from:

- Cross-corpus splits (Dolma vs FineWeb): topical / stylistic drift between
  corpora inflates AUROC for reasons unrelated to memorization.
- Temporal splits (pre- vs post-cutoff): language drift over time produces
  the same artefact (cf. MIMIR §3 — Duan et al. 2024).

An optional MIMIR-style n-gram filter is provided to drop near-duplicates
between members and non-members.

Defaults target OLMo-3-1025-7B; will not fit on a low-RAM laptop. Run on a
GPU server.
"""

from collections.abc import Iterable

from datasets import Dataset, load_dataset

from paname.io.dataset import MIADataset
from paname.signal_extraction.model_wrappers.huggingface_lm import HuggingfaceCausalLMWrapper
from paname.use_cases.base import PanameUseCase
from paname.use_cases.huggingface_text_helpers import (
    huggingface_dataloader_builder,
    load_causal_language_model_and_tokenizer,
)


_MODEL_NAME = "allenai/Olmo-3-1025-7B"
_REFERENCE_MODEL_NAME = "gpt2"
_MAX_LENGTH = 512
_SEED = 42
_N_MEMBERS = 1000
_N_NONMEMBERS = 1000

# Default: overall Dolma vs Paloma's uniform Dolma held-out sample.
# Per-source variants below pair Dolma sub-corpora with their matching Paloma config.
_DOLMA_DATASET = "allenai/dolma"
_DOLMA_CONFIG: str | None = None
_PALOMA_DATASET = "allenai/paloma"
_PALOMA_CONFIG = "dolma-v1_5"


def _word_ngrams(text: str, n: int) -> set[tuple[str, ...]]:
    tokens = text.split()
    if len(tokens) < n:
        return set()
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def _ngram_overlap_fraction(text: str, reference_ngrams: set[tuple[str, ...]], n: int) -> float:
    """Fraction of `text`'s n-grams that also appear in `reference_ngrams`."""
    grams = _word_ngrams(text, n)
    if not grams:
        return 0.0
    return sum(1 for g in grams if g in reference_ngrams) / len(grams)


def _filter_near_duplicates(
    members: list[str],
    nonmembers: list[str],
    ngram: int,
    overlap_threshold: float,
) -> tuple[list[str], list[str]]:
    """Drop members/non-members that share more than `overlap_threshold` n-grams with the other side.

    MIMIR-style cleanup: ensures the (member, non-member) split labels reflect membership
    rather than near-duplication.
    """
    member_grams: set[tuple[str, ...]] = set()
    for m in members:
        member_grams.update(_word_ngrams(m, ngram))
    nonmember_grams: set[tuple[str, ...]] = set()
    for nm in nonmembers:
        nonmember_grams.update(_word_ngrams(nm, ngram))

    members_kept = [m for m in members if _ngram_overlap_fraction(m, nonmember_grams, ngram) <= overlap_threshold]
    nonmembers_kept = [
        nm for nm in nonmembers if _ngram_overlap_fraction(nm, member_grams, ngram) <= overlap_threshold
    ]
    return members_kept, nonmembers_kept


def _take_texts(stream: Iterable[dict], n: int, text_field: str) -> list[str]:
    out: list[str] = []
    for row in stream:
        if len(out) >= n:
            break
        text = row.get(text_field)
        if isinstance(text, str) and text:
            out.append(text)
    return out


def build_dolma_paloma_membership_dataset(
    dolma_dataset: str = _DOLMA_DATASET,
    dolma_config: str | None = _DOLMA_CONFIG,
    paloma_dataset: str = _PALOMA_DATASET,
    paloma_config: str = _PALOMA_CONFIG,
    seed: int = _SEED,
    n_members: int = _N_MEMBERS,
    n_nonmembers: int = _N_NONMEMBERS,
    text_field: str = "text",
    ngram: int | None = None,
    overlap_threshold: float | None = None,
) -> Dataset:
    """Build IID member/non-member dataset for OLMo from Dolma + Paloma held-out.

    If `ngram` and `overlap_threshold` are set, drop near-duplicate pairs (MIMIR-style)
    so labels reflect membership rather than text reuse across the split.
    """
    print(f"Streaming members from {dolma_dataset} (config={dolma_config})...")
    members_stream = load_dataset(dolma_dataset, name=dolma_config, split="train", streaming=True)
    members = _take_texts(members_stream, n_members, text_field)

    print(f"Loading non-members from {paloma_dataset} (config={paloma_config})...")
    nonmembers_stream = load_dataset(paloma_dataset, name=paloma_config, split="val", streaming=True)
    nonmembers = _take_texts(nonmembers_stream, n_nonmembers, text_field)

    if ngram is not None and overlap_threshold is not None:
        before = (len(members), len(nonmembers))
        members, nonmembers = _filter_near_duplicates(members, nonmembers, ngram, overlap_threshold)
        print(f"N-gram filter (n={ngram}, threshold={overlap_threshold}): {before} -> ({len(members)}, {len(nonmembers)})")

    rows = [{"text": t, "membership": 1} for t in members] + [{"text": t, "membership": 0} for t in nonmembers]
    dataset = Dataset.from_list(rows)
    dataset = dataset.shuffle(seed=seed)
    return dataset


def make_olmo_paloma_use_case(
    model_name: str = _MODEL_NAME,
    reference_model_name: str = _REFERENCE_MODEL_NAME,
    dolma_dataset: str = _DOLMA_DATASET,
    dolma_config: str | None = _DOLMA_CONFIG,
    paloma_dataset: str = _PALOMA_DATASET,
    paloma_config: str = _PALOMA_CONFIG,
    n_members: int = _N_MEMBERS,
    n_nonmembers: int = _N_NONMEMBERS,
    seed: int = _SEED,
    max_length: int = _MAX_LENGTH,
    ngram: int | None = None,
    overlap_threshold: float | None = None,
    name_suffix: str | None = None,
) -> PanameUseCase:
    """Build an OLMo + Dolma/Paloma `PanameUseCase` (IID by construction)."""

    def _load_model_wrapper() -> HuggingfaceCausalLMWrapper:
        model, tokenizer = load_causal_language_model_and_tokenizer(model_name, model_max_length=max_length)
        return HuggingfaceCausalLMWrapper(model, tokenizer=tokenizer)

    def _load_reference_model_wrapper() -> HuggingfaceCausalLMWrapper:
        model, tokenizer = load_causal_language_model_and_tokenizer(
            reference_model_name, model_max_length=max_length
        )
        return HuggingfaceCausalLMWrapper(model, tokenizer=tokenizer)

    def _load_dataset() -> MIADataset:
        return MIADataset(
            build_dolma_paloma_membership_dataset(
                dolma_dataset=dolma_dataset,
                dolma_config=dolma_config,
                paloma_dataset=paloma_dataset,
                paloma_config=paloma_config,
                seed=seed,
                n_members=n_members,
                n_nonmembers=n_nonmembers,
                ngram=ngram,
                overlap_threshold=overlap_threshold,
            )
        )

    short_model = model_name.split("/")[-1]
    suffix = f"_{name_suffix}" if name_suffix else f"_{paloma_config}"
    return PanameUseCase(
        name=f"dolma_paloma_{short_model}{suffix}",
        model_wrapper_factory=_load_model_wrapper,
        audit_dataset_factory=_load_dataset,
        dataloader_builder=huggingface_dataloader_builder,
        target_model_name=model_name,
        reference_model_wrapper_factory=_load_reference_model_wrapper,
    )


# Default: OLMo-3-7B vs Paloma's uniform Dolma held-out sample (mixed sources).
OLMO3_7B_DOLMA_PALOMA = make_olmo_paloma_use_case()

# Per-source variants — pair a Dolma sub-corpus with the matching Paloma config so
# members and non-members come from the same Dolma sub-source (closer to MIMIR's
# per-subset evaluation: pile_cc, github, arxiv, ...).
OLMO3_7B_DOLMA_PALOMA_SUBREDDITS = make_olmo_paloma_use_case(
    paloma_config="dolma_100_subreddits",
    name_suffix="subreddits",
)
OLMO3_7B_DOLMA_PALOMA_PROGRAMMING = make_olmo_paloma_use_case(
    paloma_config="dolma_100_programming_languages",
    name_suffix="programming",
)
