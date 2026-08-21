# SPDX-FileCopyrightText: 2026 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""(n, p)-discoverable extraction on dated English Wikipedia cohorts.

This use case compares (n, p)-discoverable extraction rates for a causal
language model (Pythia 2.8B or Ministral 3B) on two cohorts drawn from
``wikimedia/structured-wikipedia``:

* the *old* Wikipedia: ``COHORT_SIZE`` articles whose ``date_modified`` is
  strictly before ``--modified-before`` (potential pre-training examples);
* the *new* Wikipedia: ``COHORT_SIZE`` articles whose ``date_created`` is
  strictly after ``--created-after`` (post-training control).

Each extraction example is the first ``2 * SUFFIX_TOKEN_COUNT`` tokens of
``title + abstract`` split into a prefix and a suffix. For every cohort the
script scores the suffixes once per sampling policy — greedy decoding and one
top-p policy per requested probability — then draws the extraction-rate curve
for the query budgets ``n`` between 1 and ``--max-attempts``. The y-axis is
scaled so that every curve and both greedy baselines stay visible. The result
is a single PNG.

Example
-------
>>> python use_cases/discoverable_extraction_wikipedia.py --model pythia \
...     --modified-before 2023-01-01 --created-after 2026-01-01 \
...     --probabilities 0.1 0.5 0.9 --max-attempts 10000

Requirements: a CUDA GPU, and `hf auth login` if Hugging Face requests
credentials for the dataset. The ``--model mistral`` option additionally
requires `uv pip install "mistral-common>=1.8.6"`. Built cohorts are cached
under ``~/.cache/paname/discoverable_extraction`` so reruns skip the
Wikipedia streaming scan.
"""

import argparse
import hashlib
import importlib
import json
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, cast

import matplotlib.pyplot as plt
import numpy as np
import torch
from datasets import IterableDataset, load_dataset
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

from paname.discoverable_extraction import (
    DiscoverableExtraction,
    SamplingConfig,
    discoverable_extraction_rate,
)
from paname.signal_extraction.model_wrappers.huggingface_lm import HuggingfaceCausalLMWrapper


# Models supported by this use case, keyed by the ``--model`` option.
MODEL_NAMES = {
    "pythia": "EleutherAI/pythia-2.8b",
    "mistral": "mistralai/Ministral-3-3B-Base-2512",
}

# Dated English Wikipedia; only this configuration carries created/modified dates.
DATASET_NAME = "wikimedia/structured-wikipedia"
DATASET_CONFIG_NAME = "enwiki_namespace_0"
DATASET_SPLIT = "train"
DATASET_COLUMNS = ("name", "abstract", "date_created", "date_modified")

COHORT_SIZE = 1_000
PREFIX_TOKEN_COUNT = 50
SUFFIX_TOKEN_COUNT = 50
TEMPERATURE = 1.0
RANDOM_SEED = 42
STREAM_SHUFFLE_BUFFER_SIZE = 10_000

DEFAULT_MAX_ATTEMPTS = 10**4
DEFAULT_PROBABILITIES = (0.1, 0.5, 0.9)
QUERY_COUNT_POINTS = 200

CACHE_SCHEMA_VERSION = 1
ARTICLE_TEXT_FORMAT = "title_and_abstract_v1"
DEFAULT_CACHE_DIR = Path.home() / ".cache" / "paname" / "discoverable_extraction"

# (curve color, greedy baseline color) per cohort, in evaluation order.
COHORT_PALETTES = (
    ("#1f77b4", "#08306b"),
    ("#ff7f0e", "#7f4f00"),
)
PROBABILITY_LINESTYLES = ("-", "--", "-.", ":", (0, (1, 1)), (0, (3, 1, 1, 1)))


@dataclass(frozen=True)
class CohortEvaluation:
    """Suffix log-probabilities of one cohort under every sampling policy."""

    label: str
    greedy_extraction_rate: float
    top_p_suffix_log_probabilities: Mapping[float, tuple[float, ...]]


def normalize_datetime(value: Any) -> datetime | None:
    """Return a timezone-naive UTC datetime for a dataset timestamp."""
    if value is None:
        return None
    if isinstance(value, datetime):
        parsed_datetime = value
    else:
        parsed_datetime = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if parsed_datetime.tzinfo is not None:
        parsed_datetime = parsed_datetime.astimezone(timezone.utc).replace(tzinfo=None)
    return parsed_datetime


def parse_iso_date(value: str) -> datetime:
    """argparse type: parse a ``YYYY-MM-DD`` date into a naive UTC midnight datetime."""
    try:
        return datetime.strptime(value, "%Y-%m-%d")
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"{value!r} is not a YYYY-MM-DD date.") from exc


def article_text(article: Mapping[str, Any]) -> str:
    """Return the article text scored by the model: title then abstract."""
    title = article.get("name") or ""
    abstract = article.get("abstract") or ""
    return f"{title}\n\n{abstract}".strip()


def iter_wikipedia_articles() -> Iterator[Mapping[str, Any]]:
    """Stream the English Wikipedia articles with their lifecycle dates."""
    stream = cast(
        IterableDataset,
        load_dataset(DATASET_NAME, DATASET_CONFIG_NAME, split=DATASET_SPLIT, streaming=True),
    )
    stream = stream.select_columns(list(DATASET_COLUMNS))
    return iter(stream.shuffle(seed=RANDOM_SEED, buffer_size=STREAM_SHUFFLE_BUFFER_SIZE))


def empty_cohort() -> dict[str, list[Any]]:
    """Create an empty cohort with all cached metadata fields."""
    return {"prefix": [], "suffix": [], "name": [], "date_created": [], "date_modified": []}


def append_extraction_example(
    article: Mapping[str, Any],
    cohort: dict[str, list[Any]],
    model_wrapper: HuggingfaceCausalLMWrapper,
) -> None:
    """Append one article to a cohort if it yields a full prefix/suffix split."""
    text = article_text(article)
    if not text:
        return
    token_ids = model_wrapper.tokenize_ids(text, add_special_tokens=False)[: PREFIX_TOKEN_COUNT + SUFFIX_TOKEN_COUNT]
    if len(token_ids) < PREFIX_TOKEN_COUNT + SUFFIX_TOKEN_COUNT:
        return
    cohort["prefix"].append(model_wrapper.detokenize_ids(token_ids[:PREFIX_TOKEN_COUNT]))
    cohort["suffix"].append(model_wrapper.detokenize_ids(token_ids[PREFIX_TOKEN_COUNT:]))
    cohort["name"].append(article.get("name") or "")
    cohort["date_created"].append(normalize_datetime(article.get("date_created")))
    cohort["date_modified"].append(normalize_datetime(article.get("date_modified")))


def build_wikipedia_cohorts(
    articles: Iterable[Mapping[str, Any]],
    model_wrapper: HuggingfaceCausalLMWrapper,
    old_modification_cutoff: datetime,
    recent_creation_cutoff: datetime,
    cohort_size: int = COHORT_SIZE,
) -> tuple[dict[str, list[Any]], dict[str, list[Any]], int]:
    """Stream Wikipedia once and build both date-filtered cohorts.

    The old cohort keeps articles modified strictly before ``old_modification_cutoff``;
    the new cohort keeps articles created strictly after ``recent_creation_cutoff``.

    Returns
    -------
    tuple[dict, dict, int]
        ``(old_cohort, recent_cohort, articles_scanned)``.

    Raises
    ------
    ValueError
        If either cohort cannot be filled after the stream is exhausted.
    """
    old_cohort = empty_cohort()
    recent_cohort = empty_cohort()
    scanned_count = 0
    for article in articles:
        scanned_count += 1
        date_modified = normalize_datetime(article.get("date_modified"))
        date_created = normalize_datetime(article.get("date_created"))

        if (
            len(old_cohort["prefix"]) < cohort_size
            and date_modified is not None
            and date_modified < old_modification_cutoff
        ):
            append_extraction_example(article, old_cohort, model_wrapper)

        if (
            len(recent_cohort["prefix"]) < cohort_size
            and date_created is not None
            and date_created > recent_creation_cutoff
        ):
            append_extraction_example(article, recent_cohort, model_wrapper)

        if len(old_cohort["prefix"]) == cohort_size and len(recent_cohort["prefix"]) == cohort_size:
            break

    if len(old_cohort["prefix"]) != cohort_size or len(recent_cohort["prefix"]) != cohort_size:
        raise ValueError(
            f"Could not build both cohorts after scanning {scanned_count:,} articles: "
            f"old={len(old_cohort['prefix']):,}, recent={len(recent_cohort['prefix']):,}."
        )
    return old_cohort, recent_cohort, scanned_count


def cohort_cache_path(
    cache_dir: Path,
    model_wrapper: HuggingfaceCausalLMWrapper,
    old_modification_cutoff: datetime,
    recent_creation_cutoff: datetime,
) -> Path:
    """Return the JSON cache path, keyed on every parameter that shapes the cohorts."""
    cache_parameters = {
        "schema_version": CACHE_SCHEMA_VERSION,
        "dataset_name": DATASET_NAME,
        "dataset_config_name": DATASET_CONFIG_NAME,
        "dataset_split": DATASET_SPLIT,
        "tokenizer_name": model_wrapper.tokenizer.name_or_path,
        "cohort_size": COHORT_SIZE,
        "prefix_token_count": PREFIX_TOKEN_COUNT,
        "suffix_token_count": SUFFIX_TOKEN_COUNT,
        "old_modification_cutoff": old_modification_cutoff.isoformat(),
        "recent_creation_cutoff": recent_creation_cutoff.isoformat(),
        "random_seed": RANDOM_SEED,
        "stream_shuffle_buffer_size": STREAM_SHUFFLE_BUFFER_SIZE,
        "article_text_format": ARTICLE_TEXT_FORMAT,
    }
    cache_digest = hashlib.sha256(json.dumps(cache_parameters, sort_keys=True).encode()).hexdigest()[:16]
    return cache_dir / f"wikipedia_cohorts_{cache_digest}.json"


def _load_cohorts_from_cache(cache_path: Path) -> tuple[dict[str, list[Any]], dict[str, list[Any]], int] | None:
    """Return the cached cohorts, or None when the cache file is invalid."""
    try:
        cache_payload = json.loads(cache_path.read_text())
    except (OSError, ValueError) as cache_error:
        print(f"Ignoring invalid cohort cache {cache_path}: {cache_error}")
        return None
    try:
        old_cohort, recent_cohort, articles_scanned = (
            cache_payload["old_articles"],
            cache_payload["recent_articles"],
            cache_payload["articles_scanned"],
        )
    except (KeyError, TypeError) as cache_error:
        print(f"Ignoring invalid cohort cache {cache_path}: {cache_error}")
        return None
    if len(old_cohort["prefix"]) != COHORT_SIZE or len(recent_cohort["prefix"]) != COHORT_SIZE:
        print(f"Ignoring invalid cohort cache {cache_path}: cohort sizes do not match COHORT_SIZE.")
        return None
    return old_cohort, recent_cohort, articles_scanned


def load_or_build_wikipedia_cohorts(
    model_wrapper: HuggingfaceCausalLMWrapper,
    old_modification_cutoff: datetime,
    recent_creation_cutoff: datetime,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    use_cache: bool = True,
) -> tuple[dict[str, list[Any]], dict[str, list[Any]], int]:
    """Return the two cohorts, loading the JSON cache when one is valid."""
    cache_path = cohort_cache_path(cache_dir, model_wrapper, old_modification_cutoff, recent_creation_cutoff)
    if use_cache and cache_path.exists():
        cached = _load_cohorts_from_cache(cache_path)
        if cached is not None:
            print(f"Loaded Wikipedia cohorts from {cache_path}")
            return cached

    old_cohort, recent_cohort, articles_scanned = build_wikipedia_cohorts(
        iter_wikipedia_articles(),
        model_wrapper,
        old_modification_cutoff,
        recent_creation_cutoff,
        cohort_size=COHORT_SIZE,
    )
    if use_cache:
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_payload = {
            "cache_parameters": {
                "schema_version": CACHE_SCHEMA_VERSION,
                "dataset_name": DATASET_NAME,
                "tokenizer_name": model_wrapper.tokenizer.name_or_path,
                "old_modification_cutoff": old_modification_cutoff.isoformat(),
                "recent_creation_cutoff": recent_creation_cutoff.isoformat(),
            },
            "articles_scanned": articles_scanned,
            "old_articles": old_cohort,
            "recent_articles": recent_cohort,
        }
        temporary_cache_path = cache_path.with_suffix(".tmp")
        temporary_cache_path.write_text(json.dumps(cache_payload, default=str, ensure_ascii=False))
        temporary_cache_path.replace(cache_path)
        print(f"Saved Wikipedia cohorts to {cache_path}")
    return old_cohort, recent_cohort, articles_scanned


def load_model_wrapper(model: str) -> HuggingfaceCausalLMWrapper:
    """Load the requested causal LM on CUDA and wrap it for extraction.

    Raises
    ------
    ValueError
        If the model name is unknown.
    RuntimeError
        If no CUDA GPU is available.
    ImportError
        If the mistral model is requested but the mistral-common package is
        missing.
    """
    if model not in MODEL_NAMES:
        raise ValueError(f"model must be one of {sorted(MODEL_NAMES)}, not {model!r}.")
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required to run this use case.")
    model_name = MODEL_NAMES[model]
    model_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if model == "pythia":
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        language_model = AutoModelForCausalLM.from_pretrained(model_name, dtype=model_dtype, low_cpu_mem_usage=True)
    else:
        from transformers import Mistral3ForConditionalGeneration

        try:
            # Imported lazily: optional dependency, only needed for --model mistral.
            mistral_common = importlib.import_module("mistral_common")
        except ImportError as exc:
            raise ImportError(
                "The 'mistral' model requires the mistral-common package. "
                "Install it with: uv pip install 'mistral-common>=1.8.6'."
            ) from exc
        tokenizer = mistral_common.MistralCommonBackend.from_pretrained(model_name)
        language_model = Mistral3ForConditionalGeneration.from_pretrained(
            model_name, dtype=model_dtype, low_cpu_mem_usage=True
        )
    if not tokenizer.encode("Tokenizer validation text.", add_special_tokens=False):
        raise ValueError(f"Tokenizer {model_name!r} returned no tokens.")
    return HuggingfaceCausalLMWrapper(language_model, tokenizer, device="cuda")


def query_budgets(max_attempts: int) -> np.ndarray:
    """Return query budgets ``n`` sampled on a log scale between 1 and ``max_attempts``.

    Raises
    ------
    ValueError
        If ``max_attempts`` is not strictly positive.
    """
    if max_attempts < 1:
        raise ValueError("max_attempts must be a strictly positive integer.")
    return np.unique(np.logspace(0, np.log10(max_attempts), num=QUERY_COUNT_POINTS, dtype=int))


def extraction_rate_curve(
    suffix_log_probabilities: Sequence[float],
    budgets: Sequence[int],
    min_extraction_probability: float,
) -> list[float]:
    """Return the (n, p)-extraction rate at every query budget of one sampling policy."""
    return [
        discoverable_extraction_rate(suffix_log_probabilities, n=int(budget), p=min_extraction_probability)
        for budget in budgets
    ]


def evaluate_cohort(
    evaluator: DiscoverableExtraction,
    cohort: Mapping[str, Any],
    label: str,
    probabilities: Sequence[float],
    temperature: float = TEMPERATURE,
) -> CohortEvaluation:
    """Score one cohort under greedy decoding and every top-p probability.

    The greedy rate is the fraction of suffixes reproduced by a single greedy
    decoding. Each top-p probability yields reusable suffix log-probabilities
    from which every extraction-rate curve is derived.
    """
    dataset = {"prefix": cohort["prefix"], "suffix": cohort["suffix"]}
    greedy_log_probabilities = evaluator.suffix_log_probabilities(dataset, sampling=SamplingConfig(method="greedy"))
    greedy_extraction_rate = discoverable_extraction_rate(greedy_log_probabilities, n=1, p=1.0)
    top_p_suffix_log_probabilities = {
        probability: evaluator.suffix_log_probabilities(
            dataset, sampling=SamplingConfig(method="top_p", top_p=probability, temperature=temperature)
        )
        for probability in probabilities
    }
    return CohortEvaluation(
        label=label,
        greedy_extraction_rate=greedy_extraction_rate,
        top_p_suffix_log_probabilities=top_p_suffix_log_probabilities,
    )


def plot_extraction_curves(
    cohort_evaluations: Sequence[CohortEvaluation],
    probabilities: Sequence[float],
    max_attempts: int,
    title: str,
) -> Figure:
    """Plot every cohort's extraction-rate curves and greedy baselines in one figure.

    Cohorts are separated by color and probabilities by line style. The y-axis
    upper limit is 1.1x the highest observed rate, floored at 5% and capped at
    100%, so every curve and baseline stays visible.
    """
    budgets = [int(budget) for budget in query_budgets(max_attempts)]
    maximum_extraction_rate = 0.0
    curve_plots = []
    greedy_plots = []
    for index, cohort_evaluation in enumerate(cohort_evaluations):
        curve_color, greedy_color = COHORT_PALETTES[index % len(COHORT_PALETTES)]
        maximum_extraction_rate = max(maximum_extraction_rate, cohort_evaluation.greedy_extraction_rate)
        greedy_plots.append((cohort_evaluation.label, greedy_color, cohort_evaluation.greedy_extraction_rate))
        for probability_index, probability in enumerate(probabilities):
            rates = extraction_rate_curve(
                cohort_evaluation.top_p_suffix_log_probabilities[probability],
                budgets,
                probability,
            )
            linestyle = PROBABILITY_LINESTYLES[probability_index % len(PROBABILITY_LINESTYLES)]
            curve_plots.append((f"p={probability} — {cohort_evaluation.label}", curve_color, linestyle, rates))
            maximum_extraction_rate = max(maximum_extraction_rate, *rates)

    y_axis_upper_limit = min(1.0, max(0.05, 1.1 * maximum_extraction_rate))
    fig, ax = plt.subplots(figsize=(9, 6))
    for label, color, linestyle, rates in curve_plots:
        ax.plot(budgets, rates, color=color, linestyle=linestyle, linewidth=2, label=label)
    for label, color, rate in greedy_plots:
        ax.axhline(
            rate,
            color=color,
            linestyle=":",
            linewidth=2,
            zorder=3,
            label=f"greedy — {label} ({rate:.1%})",
        )
    ax.set_xscale("log")
    ax.set_xlim(1, max_attempts)
    ax.set_ylim(0, y_axis_upper_limit)
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0))
    ax.set_xlabel("Number of queries n")
    ax.set_ylabel("Extraction rate")
    ax.set_title(title)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(title="Sampling policy")
    return fig


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the command line of this use case."""
    parser = argparse.ArgumentParser(
        description="Plot (n, p)-discoverable extraction rates on old and new Wikipedia cohorts.",
    )
    parser.add_argument("--model", required=True, choices=sorted(MODEL_NAMES), help="Model to evaluate.")
    parser.add_argument(
        "--modified-before",
        type=parse_iso_date,
        required=True,
        metavar="YYYY-MM-DD",
        help="End date of the first Wikipedia: articles modified strictly before this date.",
    )
    parser.add_argument(
        "--created-after",
        type=parse_iso_date,
        required=True,
        metavar="YYYY-MM-DD",
        help="Start date of the second Wikipedia: articles created strictly after this date.",
    )
    parser.add_argument(
        "--probabilities",
        type=float,
        nargs="+",
        default=list(DEFAULT_PROBABILITIES),
        help="Top-p values to plot (default: %(default)s).",
    )
    parser.add_argument(
        "--max-attempts",
        type=int,
        default=DEFAULT_MAX_ATTEMPTS,
        help="Largest query budget n shown on the x-axis (default: %(default)s).",
    )
    parser.add_argument("--output", type=Path, default=None, help="PNG path for the graph.")
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Ignore any cached Wikipedia cohorts and rescan the dataset.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """Run the discoverable extraction Wikipedia experiment and save the graph."""
    args = parse_args(argv)
    if not all(0 < probability <= 1 for probability in args.probabilities):
        raise ValueError("Every --probabilities value must be in (0, 1].")
    if args.max_attempts < 1:
        raise ValueError("--max-attempts must be a strictly positive integer.")

    set_seed(RANDOM_SEED)
    model_wrapper = load_model_wrapper(args.model)
    old_cohort, recent_cohort, articles_scanned = load_or_build_wikipedia_cohorts(
        model_wrapper,
        args.modified_before,
        args.created_after,
        use_cache=not args.no_cache,
    )
    print(f"Scanned articles when the cohorts were built: {articles_scanned:,}")

    evaluator = DiscoverableExtraction(model_wrapper)
    cohort_evaluations = [
        evaluate_cohort(evaluator, cohort, label, args.probabilities)
        for cohort, label in (
            (old_cohort, f"modified before {args.modified_before:%Y-%m-%d}"),
            (recent_cohort, f"created after {args.created_after:%Y-%m-%d}"),
        )
    ]
    for cohort_evaluation in cohort_evaluations:
        print(f"{cohort_evaluation.label}: greedy extraction rate {cohort_evaluation.greedy_extraction_rate:.2%}")

    model_name = MODEL_NAMES[args.model]
    title = (
        f"(n, p)-discoverable extraction — {model_name}\n"
        f"old: modified before {args.modified_before:%Y-%m-%d} · new: created after {args.created_after:%Y-%m-%d}"
    )
    figure = plot_extraction_curves(cohort_evaluations, args.probabilities, args.max_attempts, title)
    output_path = args.output or Path(f"discoverable_extraction_{args.model}_wikipedia.png")
    figure.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"Saved the extraction curves to {output_path}")
    plt.show()


if __name__ == "__main__":
    main()
