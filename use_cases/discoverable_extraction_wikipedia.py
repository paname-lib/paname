# SPDX-FileCopyrightText: 2026 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""(n, p)-discoverable extraction on dated English Wikipedia cohorts.

This use case compares (n, p)-discoverable extraction rates for a causal
language model (Pythia 2.8B or Ministral 3B) on two Wikipedia cohorts:

* the *old* Wikipedia: potential pre-training examples. For ``--model pythia``
  it defaults to The Pile's English Wikipedia (Pythia was trained on The
  Pile): ``--cohort-size`` documents (default 1000) sampled from
  ``timaeus/pile-wikipedia_en``, a pre-filtered copy of The Pile's Wikipedia
  component. Otherwise it is ``--cohort-size`` articles whose
  ``date_modified`` is strictly before ``--modified-before``.
* the *new* Wikipedia: ``--cohort-size`` articles (default 1000) whose
  ``date_created`` is strictly after ``--created-after`` (post-training
  control).

Each extraction example is the first ``2 * SUFFIX_TOKEN_COUNT`` tokens of the
document text (``title + abstract`` for the structured Wikipedia, the whole
document for The Pile) split into a prefix and a suffix. For every cohort the
script scores the suffixes under greedy decoding and the sampling policy
requested with ``--sampling`` (top-k by default, with ``--top-k`` = 40), then
draws the extraction-rate curve of each requested probability threshold
``p`` for the query budgets ``n`` between 1 and ``--max-attempts``. The
y-axis is scaled so that every curve and both greedy baselines stay visible.
The result is a single PNG.

The sampling policy is carried by the repository-wide
:class:`~paname.signal_extraction.model_wrappers.text_sampling.TextSamplingParameters`
and scored by :class:`~paname.extraction_techniques.discoverable_extraction.evaluation.DiscoverableExtraction`
on the top-k causal logprobs signal: greedy scores the argmax only, top-k
keeps the top ``top_k`` candidates, and the nucleus (top-p) caps the
per-position nucleus at the top-``top_k`` fetch budget.

Examples
--------
Pythia against the Wikipedia of The Pile it was trained on (the old cohort is
sampled from The Pile, so no ``--modified-before`` is needed):

>>> python use_cases/discoverable_extraction_wikipedia.py --model pythia \
...     --created-after 2026-01-01

A date-filtered old Wikipedia (any model, or pythia with --no-pile-wikipedia):

>>> python use_cases/discoverable_extraction_wikipedia.py --model pythia \
...     --modified-before 2023-01-01 --created-after 2026-01-01 \
...     --probabilities 0.1 0.5 0.9 --max-attempts 10000

Requirements: a CUDA GPU, and `hf auth login` if Hugging Face requests
credentials for a dataset. The ``--model mistral`` option additionally
requires `uv pip install "mistral-common>=1.8.6"`. Each cohort is cached
under ``~/.cache/paname/discoverable_extraction`` as one JSON file per
cohort, keyed on its hyperparameters: a rerun with the same model, source and
dates reuses the cached cohorts instead of resampling or rescanning. Unless
``--output`` is given, the PNG name encodes the model, the old cohort source
or date, the cohort size, the sampling policy, the probabilities, and the
maximum number of attempts.
"""

import argparse
import hashlib
import importlib
import json
import logging
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import matplotlib.pyplot as plt
import numpy as np
import torch
from datasets import Dataset, IterableDataset, load_dataset
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

from paname.config import configure_logging
from paname.extraction_techniques.discoverable_extraction.evaluation import DiscoverableExtraction
from paname.extraction_techniques.discoverable_extraction.metrics import discoverable_extraction_rate
from paname.signal_extraction.model_wrappers.huggingface_lm import HuggingfaceCausalLMWrapper
from paname.signal_extraction.model_wrappers.huggingface_text_utils import make_token_id_batch_preprocessor
from paname.signal_extraction.model_wrappers.text_sampling import TextSamplingParameters
from paname.typing import DatasetLike


logger = logging.getLogger(f"paname.use_cases.{Path(__file__).stem}")

# Models supported by this use case, keyed by the ``--model`` option.
MODEL_NAMES = {
    "pythia": "EleutherAI/pythia-2.8b",
    "mistral": "mistralai/Ministral-3-3B-Base-2512",
}

# Sources of a Wikipedia cohort: a date-filtered structured Wikipedia, or the
# English Wikipedia component of The Pile.
STRUCTURED_WIKIPEDIA_SOURCE = "structured_wikipedia"
PILE_WIKIPEDIA_SOURCE = "pile_wikipedia"

# Dated English Wikipedia; only this configuration carries created/modified dates.
DATASET_NAME = "wikimedia/structured-wikipedia"
DATASET_CONFIG_NAME = "enwiki_namespace_0"
DATASET_SPLIT = "train"
DATASET_COLUMNS = ("name", "abstract", "date_created", "date_modified")

# Pythia was trained on The Pile, whose English Wikipedia component is the
# wikipedia/20200301.en dump (see "Datasheet for the Pile", arXiv:2201.07311);
# this is a pre-filtered copy of that component (100,000 documents, text column).
PILE_DATASET_NAME = "timaeus/pile-wikipedia_en"
PILE_DATASET_SPLIT = "train"
PILE_DOCUMENT_COLUMN = "text"

COHORT_SIZE = 1_000
PREFIX_TOKEN_COUNT = 50
SUFFIX_TOKEN_COUNT = 50
TEMPERATURE = 1.0
TOP_K = 40
TOP_P = 0.9
RANDOM_SEED = 42
STREAM_SHUFFLE_BUFFER_SIZE = 10_000

DEFAULT_MAX_ATTEMPTS = 10**4
DEFAULT_PROBABILITIES = (0.1, 0.5, 0.9)
QUERY_COUNT_POINTS = 200

CACHE_SCHEMA_VERSION = 3
ARTICLE_TEXT_FORMAT = "title_and_abstract_v1"
DEFAULT_CACHE_DIR = Path.home() / ".cache" / "paname" / "discoverable_extraction"

# Line style per cohort, in evaluation order: the old Wikipedia is solid,
# the recent Wikipedia is dotted.
COHORT_LINESTYLES = ("-", ":")
# One color per probability threshold p, in the order of the --probabilities values.
PROBABILITY_COLORS = (
    "#1f77b4",
    "#ff7f0e",
    "#2ca02c",
    "#d62728",
    "#9467bd",
    "#8c564b",
    "#e377c2",
    "#7f7f7f",
    "#bcbd22",
    "#17becf",
)
# Color of the horizontal greedy baselines, separated by the cohort line style.
GREEDY_COLOR = "#333333"


@dataclass(frozen=True)
class CohortSpec:
    """Selection rule of one Wikipedia cohort.

    Attributes
    ----------
    key:
        Stable name of the cohort, used in its cache filename and results.
    source:
        Where the cohort is drawn from: ``STRUCTURED_WIKIPEDIA_SOURCE`` or
        ``PILE_WIKIPEDIA_SOURCE``.
    date_field:
        For structured Wikipedia cohorts: the dataset column holding the
        lifecycle date the cohort is filtered on.
    cutoff:
        For structured Wikipedia cohorts: the boundary date of the cohort.
    strictly_after:
        For structured Wikipedia cohorts: when True the cohort keeps articles
        whose date is strictly after the cutoff, otherwise strictly before.
    """

    key: str
    source: str
    date_field: str | None = None
    cutoff: datetime | None = None
    strictly_after: bool = False


@dataclass(frozen=True)
class CohortEvaluation:
    """Greedy rate and suffix log-probabilities of one cohort under its sampling policy."""

    label: str
    greedy_extraction_rate: float
    sampling_parameters: TextSamplingParameters
    sampling_suffix_log_probabilities: tuple[float, ...]


def normalize_datetime(value: Any) -> datetime | None:
    """Return a timezone-naive UTC datetime for a dataset timestamp."""
    if value is None:
        return None
    if isinstance(value, datetime):
        parsed_datetime = value
    else:
        parsed_datetime = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if parsed_datetime.tzinfo is not None:
        parsed_datetime = parsed_datetime.astimezone(UTC).replace(tzinfo=None)
    return parsed_datetime


def parse_iso_date(value: str) -> datetime:
    """argparse type: parse a ``YYYY-MM-DD`` date into a naive UTC midnight datetime."""
    try:
        return datetime.strptime(value, "%Y-%m-%d")
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"{value!r} is not a YYYY-MM-DD date.") from exc


def resolve_old_cohort_spec(model: str, modified_before: datetime | None, no_pile_wikipedia: bool) -> CohortSpec:
    """Return the spec of the old cohort.

    For --model pythia the old Wikipedia defaults to The Pile's English
    Wikipedia, since Pythia was trained on The Pile. A date-filtered
    structured Wikipedia is used when an explicit --modified-before is given
    or when --no-pile-wikipedia is set.

    Raises
    ------
    ValueError
        If a date-filtered old Wikipedia is required but no --modified-before
        date is given.
    """
    if modified_before is not None:
        return CohortSpec(
            key="old",
            source=STRUCTURED_WIKIPEDIA_SOURCE,
            date_field="date_modified",
            cutoff=modified_before,
            strictly_after=False,
        )
    if model == "pythia" and not no_pile_wikipedia:
        return CohortSpec(key="old", source=PILE_WIKIPEDIA_SOURCE)
    raise ValueError("--modified-before is required when the old Wikipedia is not sampled from The Pile.")


def resolve_sampling_parameters(sampling: str, top_k: int, top_p: float, temperature: float) -> TextSamplingParameters:
    """Map the ``--sampling`` policy to a ``TextSamplingParameters`` the evaluator can score.

    greedy and the degenerate top-k (``top_k == 1``) both score the argmax
    only; top-k keeps ``top_p == 1``; the nucleus (top-p) caps the
    per-position nucleus at the top-``top_k`` fetch budget.
    """
    if sampling not in ("greedy", "top_k", "top_p"):
        raise ValueError(f"sampling must be one of 'greedy', 'top_k' or 'top_p', got {sampling!r}.")
    if sampling == "greedy":
        return TextSamplingParameters(top_k=1)
    if sampling == "top_k":
        return TextSamplingParameters(top_k=top_k, initial_temp=temperature)
    return TextSamplingParameters(top_k=top_k, top_p=top_p, initial_temp=temperature)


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
    """Create an empty cohort with all cached metadata fields.

    The prefix and suffix are stored as token-ID sequences, the sequences
    the evaluator scores, alongside their detokenized display text.
    """
    return {
        "prefix_ids": [],
        "suffix_ids": [],
        "prefix_text": [],
        "suffix_text": [],
        "name": [],
        "date_created": [],
        "date_modified": [],
    }


def append_extraction_example(
    article: Mapping[str, Any],
    cohort: dict[str, list[Any]],
    model_wrapper: HuggingfaceCausalLMWrapper,
) -> None:
    """Append one article to a cohort if it yields a full prefix/suffix split.

    Only the token-ID sequences and metadata are stored here; the detokenized
    display texts are filled in one batched call by the cohort builders.
    """
    text = article_text(article)
    if not text:
        return
    all_token_ids = model_wrapper.tokenizer.encode(text, add_special_tokens=False)
    token_ids = all_token_ids[: PREFIX_TOKEN_COUNT + SUFFIX_TOKEN_COUNT]
    if len(token_ids) < PREFIX_TOKEN_COUNT + SUFFIX_TOKEN_COUNT:
        return
    prefix_token_ids = token_ids[:PREFIX_TOKEN_COUNT]
    suffix_token_ids = token_ids[PREFIX_TOKEN_COUNT:]
    cohort["prefix_ids"].append(prefix_token_ids)
    cohort["suffix_ids"].append(suffix_token_ids)
    cohort["name"].append(article.get("name") or "")
    cohort["date_created"].append(normalize_datetime(article.get("date_created")))
    cohort["date_modified"].append(normalize_datetime(article.get("date_modified")))


def _fill_cohort_display_texts(
    cohorts: dict[str, dict[str, list[Any]]],
    model_wrapper: HuggingfaceCausalLMWrapper,
) -> None:
    """Batch-detokenize every cohort's stored prefix/suffix ids into display texts."""
    for cohort in cohorts.values():
        cohort["prefix_text"] = model_wrapper.tokenizer.batch_decode(cohort["prefix_ids"], skip_special_tokens=True)
        cohort["suffix_text"] = model_wrapper.tokenizer.batch_decode(cohort["suffix_ids"], skip_special_tokens=True)


def build_wikipedia_cohorts(
    articles: Iterable[Mapping[str, Any]],
    model_wrapper: HuggingfaceCausalLMWrapper,
    cohort_specs: Sequence[CohortSpec],
    cohort_size: int = COHORT_SIZE,
) -> tuple[dict[str, dict[str, list[Any]]], int]:
    """Stream Wikipedia once and fill every requested cohort.

    A cohort keeps articles whose ``date_field`` is strictly after its cutoff
    when ``strictly_after`` is set, or strictly before it otherwise.

    Returns
    -------
    tuple[dict[str, dict], int]
        ``(cohorts, articles_scanned)`` with one cohort per spec key.

    Raises
    ------
    ValueError
        If a spec is not date-filtered, or any cohort cannot be filled after
        the stream is exhausted.
    """
    cohorts = {spec.key: empty_cohort() for spec in cohort_specs}
    scanned_count = 0
    for article in articles:
        scanned_count += 1
        for spec in cohort_specs:
            cohort = cohorts[spec.key]
            if len(cohort["prefix_ids"]) >= cohort_size:
                continue
            date_field = spec.date_field
            cutoff = spec.cutoff
            if date_field is None or cutoff is None:
                raise ValueError(f"Cohort {spec.key!r} requires a date field and a cutoff to be date-filtered.")
            date = normalize_datetime(article.get(date_field))
            if date is None:
                continue
            matches_cutoff = date > cutoff if spec.strictly_after else date < cutoff
            if matches_cutoff:
                append_extraction_example(article, cohort, model_wrapper)
        if all(len(cohorts[spec.key]["prefix_ids"]) == cohort_size for spec in cohort_specs):
            break

    unfilled_counts = {
        spec.key: len(cohorts[spec.key]["prefix_ids"])
        for spec in cohort_specs
        if len(cohorts[spec.key]["prefix_ids"]) != cohort_size
    }
    if unfilled_counts:
        details = ", ".join(f"{key}={count:,}" for key, count in sorted(unfilled_counts.items()))
        raise ValueError(f"Could not fill every cohort after scanning {scanned_count:,} articles: {details}.")
    _fill_cohort_display_texts(cohorts, model_wrapper)
    return cohorts, scanned_count


def build_pile_wikipedia_cohorts(
    model_wrapper: HuggingfaceCausalLMWrapper,
    cohort_specs: Sequence[CohortSpec],
    cohort_size: int = COHORT_SIZE,
) -> tuple[dict[str, dict[str, list[Any]]], int]:
    """Fill every Pile cohort from the English Wikipedia component of The Pile.

    The Pile documents carry no per-document dates, so its cohorts are
    filled with the first valid documents of a shuffled copy of the dataset.

    Returns
    -------
    tuple[dict[str, dict], int]
        ``(cohorts, documents_scanned)`` with one cohort per spec key.

    Raises
    ------
    ValueError
        If any cohort cannot be filled after the dataset is exhausted.
    """
    pile_dataset = cast(Dataset, load_dataset(PILE_DATASET_NAME, split=PILE_DATASET_SPLIT))
    shuffled = pile_dataset.shuffle(seed=RANDOM_SEED)
    cohorts = {spec.key: empty_cohort() for spec in cohort_specs}
    scanned_count = 0
    for document in shuffled:
        scanned_count += 1
        for spec in cohort_specs:
            cohort = cohorts[spec.key]
            if len(cohort["prefix_ids"]) >= cohort_size:
                continue
            pile_document = cast(Mapping[str, Any], document)
            append_extraction_example({"abstract": pile_document[PILE_DOCUMENT_COLUMN]}, cohort, model_wrapper)
        if all(len(cohorts[spec.key]["prefix_ids"]) == cohort_size for spec in cohort_specs):
            break

    unfilled_counts = {
        spec.key: len(cohorts[spec.key]["prefix_ids"])
        for spec in cohort_specs
        if len(cohorts[spec.key]["prefix_ids"]) != cohort_size
    }
    if unfilled_counts:
        details = ", ".join(f"{key}={count:,}" for key, count in sorted(unfilled_counts.items()))
        raise ValueError(f"Could not fill every cohort after scanning {scanned_count:,} Pile documents: {details}.")
    _fill_cohort_display_texts(cohorts, model_wrapper)
    return cohorts, scanned_count


def _cohort_cache_parameters(
    model_wrapper: HuggingfaceCausalLMWrapper,
    cohort_spec: CohortSpec,
    cohort_size: int,
) -> dict[str, Any]:
    """Return every parameter that shapes one cohort, for its cache key and payload."""
    cache_parameters: dict[str, Any] = {
        "schema_version": CACHE_SCHEMA_VERSION,
        "source": cohort_spec.source,
        "cohort_key": cohort_spec.key,
        "cohort_size": cohort_size,
        "tokenizer_name": model_wrapper.tokenizer.name_or_path,
        "prefix_token_count": PREFIX_TOKEN_COUNT,
        "suffix_token_count": SUFFIX_TOKEN_COUNT,
        "random_seed": RANDOM_SEED,
    }
    if cohort_spec.source == PILE_WIKIPEDIA_SOURCE:
        cache_parameters.update(
            {
                "source_dataset": PILE_DATASET_NAME,
                "source_split": PILE_DATASET_SPLIT,
                "source_document_column": PILE_DOCUMENT_COLUMN,
                "article_text_format": "pile_document_v1",
            }
        )
    elif cohort_spec.date_field is None or cohort_spec.cutoff is None:
        raise ValueError(f"Cohort {cohort_spec.key!r} requires a date field and a cutoff to be date-filtered.")
    else:
        cache_parameters.update(
            {
                "dataset_name": DATASET_NAME,
                "dataset_config_name": DATASET_CONFIG_NAME,
                "dataset_split": DATASET_SPLIT,
                "date_field": cohort_spec.date_field,
                "cutoff": cohort_spec.cutoff.isoformat(),
                "strictly_after": cohort_spec.strictly_after,
                "stream_shuffle_buffer_size": STREAM_SHUFFLE_BUFFER_SIZE,
                "article_text_format": ARTICLE_TEXT_FORMAT,
            }
        )
    return cache_parameters


def cohort_cache_path(
    cache_dir: Path,
    model_wrapper: HuggingfaceCausalLMWrapper,
    cohort_spec: CohortSpec,
    cohort_size: int,
) -> Path:
    """Return the JSON cache path of one cohort.

    The name carries the cohort key and, for readability, its source tag:
    the cutoff date for a date-filtered Wikipedia, ``pile`` for The Pile.
    The digest remains the key over every parameter that shapes the cohort.
    """
    cache_parameters = _cohort_cache_parameters(model_wrapper, cohort_spec, cohort_size)
    cache_digest = hashlib.sha256(json.dumps(cache_parameters, sort_keys=True).encode()).hexdigest()[:16]
    source_tag = "pile" if cohort_spec.source == PILE_WIKIPEDIA_SOURCE else f"{cohort_spec.cutoff:%Y-%m-%d}"
    return cache_dir / f"wikipedia_{cohort_spec.key}_{source_tag}_{cache_digest}.json"


def _load_cohort_from_cache(cache_path: Path, cohort_size: int) -> dict[str, list[Any]] | None:
    """Return the cached cohort, or None when the cache file is invalid."""
    try:
        cache_payload = json.loads(cache_path.read_text())
    except (OSError, ValueError) as cache_error:
        logger.warning("Ignoring invalid cohort cache %s: %s", cache_path, cache_error)
        return None
    try:
        prefix_count, suffix_count = (
            len(cache_payload["articles"]["prefix_ids"]),
            len(cache_payload["articles"]["suffix_ids"]),
        )
    except (KeyError, TypeError) as cache_error:
        logger.warning("Ignoring invalid cohort cache %s: %s", cache_path, cache_error)
        return None
    if prefix_count != cohort_size:
        logger.warning("Ignoring invalid cohort cache %s: cohort size does not match the requested size.", cache_path)
        return None
    if suffix_count != prefix_count:
        logger.warning("Ignoring invalid cohort cache %s: prefix and suffix sequences do not match.", cache_path)
        return None
    return cast(dict[str, list[Any]], cache_payload["articles"])


def _save_cohort_to_cache(
    cache_path: Path,
    cohort_spec: CohortSpec,
    model_wrapper: HuggingfaceCausalLMWrapper,
    cohort_size: int,
    cohort: dict[str, list[Any]],
    articles_scanned: int,
) -> None:
    """Atomically write one cohort to its JSON cache file."""
    cache_payload = {
        "cache_parameters": _cohort_cache_parameters(model_wrapper, cohort_spec, cohort_size),
        "articles_scanned": articles_scanned,
        "articles": cohort,
    }
    temporary_cache_path = cache_path.with_suffix(".tmp")
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_cache_path.write_text(json.dumps(cache_payload, default=str, ensure_ascii=False))
    temporary_cache_path.replace(cache_path)


def load_or_build_wikipedia_cohorts(
    model_wrapper: HuggingfaceCausalLMWrapper,
    cohort_specs: Sequence[CohortSpec],
    cohort_size: int = COHORT_SIZE,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    use_cache: bool = True,
) -> tuple[dict[str, dict[str, list[Any]]], int]:
    """Return every cohort, reusing the JSON cache cohort by cohort.

    A cohort is served from its cache file when one matches its
    hyperparameters (source, dates, tokenizer, and size). Only the missing
    cohorts are built: date-filtered cohorts from a single pass over the
    Wikipedia stream, Pile cohorts from a shuffled pass over the Pile
    Wikipedia, and each built cohort is written back to its own cache file.

    Returns
    -------
    tuple[dict[str, dict], int]
        ``(cohorts, articles_scanned)`` where ``articles_scanned`` counts the
        articles scanned to build the missing cohorts (0 when every cohort
        was served from the cache).
    """
    cohorts: dict[str, dict[str, list[Any]]] = {}
    missing_specs = list(cohort_specs)
    if use_cache:
        for cohort_spec in cohort_specs:
            cache_path = cohort_cache_path(cache_dir, model_wrapper, cohort_spec, cohort_size)
            if not cache_path.exists():
                continue
            cached_cohort = _load_cohort_from_cache(cache_path, cohort_size)
            if cached_cohort is None:
                continue
            logger.info("Loaded Wikipedia cohort %r from %s", cohort_spec.key, cache_path)
            cohorts[cohort_spec.key] = cached_cohort
            missing_specs.remove(cohort_spec)

    articles_scanned_by_key: dict[str, int] = {}
    if missing_specs:
        pile_specs = [spec for spec in missing_specs if spec.source == PILE_WIKIPEDIA_SOURCE]
        stream_specs = [spec for spec in missing_specs if spec.source == STRUCTURED_WIKIPEDIA_SOURCE]
        if pile_specs:
            pile_cohorts, pile_documents_scanned = build_pile_wikipedia_cohorts(
                model_wrapper, pile_specs, cohort_size=cohort_size
            )
            cohorts.update(pile_cohorts)
            for cohort_spec in pile_specs:
                articles_scanned_by_key[cohort_spec.key] = pile_documents_scanned
        if stream_specs:
            stream_cohorts, stream_articles_scanned = build_wikipedia_cohorts(
                iter_wikipedia_articles(), model_wrapper, stream_specs, cohort_size=cohort_size
            )
            cohorts.update(stream_cohorts)
            for cohort_spec in stream_specs:
                articles_scanned_by_key[cohort_spec.key] = stream_articles_scanned
        if use_cache:
            for cohort_spec in missing_specs:
                cache_path = cohort_cache_path(cache_dir, model_wrapper, cohort_spec, cohort_size)
                _save_cohort_to_cache(
                    cache_path,
                    cohort_spec,
                    model_wrapper,
                    cohort_size,
                    cohorts[cohort_spec.key],
                    articles_scanned_by_key[cohort_spec.key],
                )
                logger.info("Saved Wikipedia cohort %r to %s", cohort_spec.key, cache_path)
    return cohorts, sum(articles_scanned_by_key.values())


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
        # MistralCommonBackend is a transformers export, not a mistral_common attribute;
        # the installed transformers stubs do not declare it.
        from transformers import (
            Mistral3ForConditionalGeneration,
            MistralCommonBackend,  # type: ignore[reportAttributeAccessIssue]
        )

        try:
            # Imported lazily: optional dependency, only needed for --model mistral.
            importlib.import_module("mistral_common")
        except ImportError as exc:
            raise ImportError(
                "The 'mistral' model requires the mistral-common package. "
                "Install it with: uv pip install 'mistral-common>=1.8.6'."
            ) from exc
        tokenizer = MistralCommonBackend.from_pretrained(model_name)
        language_model = Mistral3ForConditionalGeneration.from_pretrained(
            model_name, dtype=model_dtype, low_cpu_mem_usage=True
        )
    if not tokenizer.encode("Tokenizer validation text.", add_special_tokens=False):
        raise ValueError(f"Tokenizer {model_name!r} returned no tokens.")
    # The evaluator scores token-ID sequences through the `text` column, but the
    # wrapper's default preprocessing only accepts text.
    wrapper_max_length = min(1024, tokenizer.model_max_length)
    return HuggingfaceCausalLMWrapper(
        language_model,
        tokenizer,
        custom_preprocess_batch=make_token_id_batch_preprocessor(tokenizer, wrapper_max_length),
        device="cuda",
    )


def query_budgets(max_attempts: int) -> np.ndarray:
    """Return query budgets ``n`` sampled on a log scale between 1 and ``max_attempts``.

    Raises
    ------
    ValueError
        If ``max_attempts`` is not strictly positive, or does not fit in the
        signed 64-bit integer the log-scale budgets are cast to.
    """
    if max_attempts < 1:
        raise ValueError("max_attempts must be a strictly positive integer.")
    if max_attempts > np.iinfo(np.int_).max:
        raise ValueError("max_attempts must fit in a signed 64-bit integer (the log-scale budgets are int64).")
    return np.unique(np.logspace(0, np.log10(max_attempts), num=QUERY_COUNT_POINTS, dtype=int))


def extraction_rate_curve(
    suffix_log_probabilities: Sequence[float],
    budgets: Sequence[int],
    min_extraction_probability: float,
) -> list[float]:
    """Return the (n, p)-extraction rate at every query budget of one sampling policy."""
    return [
        discoverable_extraction_rate(
            suffix_log_probabilities,
            n=int(budget),
            p=min_extraction_probability,
        )
        for budget in budgets
    ]


def sampling_name(sampling: str, top_k: int, top_p: float) -> str:
    """Return the short display name of one sampling policy, for titles and file names."""
    if sampling not in ("greedy", "top_k", "top_p"):
        raise ValueError(f"sampling must be one of 'greedy', 'top_k' or 'top_p', got {sampling!r}.")
    if sampling == "top_k":
        return f"top-k {top_k}"
    if sampling == "top_p":
        # The nucleus is capped at the top-k fetch budget: the cap is part of the policy.
        return f"top-p {top_p!r} k{top_k}"
    return "greedy"


def _cohort_dataloader_builder(data: DatasetLike) -> Iterable[DatasetLike]:
    """Batch one cohort dataset mapping for the evaluator's signal passes."""
    return Dataset.from_dict(data).iter(batch_size=64)  # type: ignore[reportArgumentType]


def evaluate_cohort(
    evaluator: DiscoverableExtraction,
    cohort: Mapping[str, Any],
    label: str,
    sampling: str = "top_k",
    top_k: int = TOP_K,
    top_p: float = TOP_P,
    temperature: float = TEMPERATURE,
) -> CohortEvaluation:
    """Score one cohort under greedy decoding and the requested sampling policy.

    The greedy rate is the fraction of suffixes reproduced by a single greedy
    decoding. The requested sampling policy (top-k by default) yields
    reusable suffix log-probabilities from which every extraction-rate curve
    (one per probability threshold) is derived.
    """
    dataset = {"prefix": cohort["prefix_ids"], "suffix": cohort["suffix_ids"]}
    greedy_parameters = TextSamplingParameters(top_k=1)
    _, greedy_log_probabilities = evaluator.compute_suffix_log_probabilities(
        dataset,
        sampling_parameters=greedy_parameters,
        dataloader_builder=_cohort_dataloader_builder,
    )
    greedy_extraction_rate = discoverable_extraction_rate(greedy_log_probabilities, n=1, p=1.0)
    sampling_parameters = resolve_sampling_parameters(sampling, top_k, top_p, temperature)
    if sampling_parameters == greedy_parameters:
        # Same argmax-only distribution: reuse the baseline signal instead of a redundant pass.
        sampling_log_probabilities = greedy_log_probabilities
    else:
        _, sampling_log_probabilities = evaluator.compute_suffix_log_probabilities(
            dataset,
            sampling_parameters=sampling_parameters,
            dataloader_builder=_cohort_dataloader_builder,
        )
    return CohortEvaluation(
        label=label,
        greedy_extraction_rate=greedy_extraction_rate,
        sampling_parameters=sampling_parameters,
        sampling_suffix_log_probabilities=sampling_log_probabilities,
    )


def plot_extraction_curves(
    cohort_evaluations: Sequence[CohortEvaluation],
    probabilities: Sequence[float],
    max_attempts: int,
    title: str,
) -> Figure:
    """Plot every cohort's extraction-rate curves and greedy baselines in one figure.

    Probability thresholds are separated by color and cohorts by line style:
    the old Wikipedia is solid, the recent Wikipedia is dotted, and the
    greedy baselines are horizontal lines in the cohort's line style. The
    y-axis upper limit is 1.1x the highest observed rate (capped at 100%,
    and 5% when no extraction was observed), so every curve and baseline
    stays visible just above the top of the data.
    """
    budgets = [int(budget) for budget in query_budgets(max_attempts)]
    maximum_extraction_rate = 0.0
    curve_plots = []
    greedy_plots = []
    for index, cohort_evaluation in enumerate(cohort_evaluations):
        cohort_linestyle = COHORT_LINESTYLES[index % len(COHORT_LINESTYLES)]
        maximum_extraction_rate = max(maximum_extraction_rate, cohort_evaluation.greedy_extraction_rate)
        greedy_plots.append(
            (cohort_evaluation.label, GREEDY_COLOR, cohort_linestyle, cohort_evaluation.greedy_extraction_rate)
        )
        for probability_index, probability in enumerate(probabilities):
            color = PROBABILITY_COLORS[probability_index % len(PROBABILITY_COLORS)]
            rates = extraction_rate_curve(
                cohort_evaluation.sampling_suffix_log_probabilities,
                budgets,
                probability,
            )
            curve_plots.append((f"p={probability} — {cohort_evaluation.label}", color, cohort_linestyle, rates))
            maximum_extraction_rate = max(maximum_extraction_rate, *rates)

    y_axis_upper_limit = min(1.0, 1.1 * maximum_extraction_rate) if maximum_extraction_rate > 0 else 0.05
    fig, ax = plt.subplots(figsize=(9, 6))
    for label, color, linestyle, rates in curve_plots:
        ax.plot(budgets, rates, color=color, linestyle=linestyle, linewidth=2, label=label)
    for label, color, linestyle, rate in greedy_plots:
        ax.axhline(
            rate,
            color=color,
            linestyle=linestyle,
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
    ax.legend(title="Threshold p (greedy baselines)")
    return fig


def default_output_path(
    model: str,
    old_cohort_spec: CohortSpec,
    created_after: datetime,
    cohort_size: int,
    sampling_display: str,
    probabilities: Sequence[float],
    max_attempts: int,
) -> Path:
    """Return the default PNG path, encoding every hyperparameter of the run."""
    # repr keeps the full float precision: :g formatting would collapse e.g. 0.9999999 and 1.0.
    probability_tag = "_".join(repr(probability) for probability in probabilities)
    sampling_tag = sampling_display.replace(" ", "_")
    if old_cohort_spec.source == PILE_WIKIPEDIA_SOURCE:
        old_tag = "old_pile"
    else:
        old_tag = f"modified_before_{old_cohort_spec.cutoff:%Y-%m-%d}"
    return Path(
        f"discoverable_extraction_{model}_"
        f"{old_tag}_"
        f"created_after_{created_after:%Y-%m-%d}_"
        f"c_{cohort_size}_"
        f"{sampling_tag}_"
        f"p_{probability_tag}_"
        f"n_{max_attempts}.png"
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the command line of this use case."""
    parser = argparse.ArgumentParser(
        description="Plot (n, p)-discoverable extraction rates on old and new Wikipedia cohorts.",
    )
    parser.add_argument("--model", required=True, choices=sorted(MODEL_NAMES), help="Model to evaluate.")
    parser.add_argument(
        "--modified-before",
        type=parse_iso_date,
        default=None,
        metavar="YYYY-MM-DD",
        help=(
            "End date of the first Wikipedia: articles modified strictly before this date. "
            "Without this option, --model pythia samples the old cohort from The Pile's "
            "English Wikipedia (disable with --no-pile-wikipedia)."
        ),
    )
    parser.add_argument(
        "--created-after",
        type=parse_iso_date,
        required=True,
        metavar="YYYY-MM-DD",
        help="Start date of the second Wikipedia: articles created strictly after this date.",
    )
    parser.add_argument(
        "--cohort-size",
        type=int,
        default=COHORT_SIZE,
        help="Number of articles kept per Wikipedia cohort (default: %(default)s).",
    )
    parser.add_argument(
        "--sampling",
        choices=("greedy", "top_k", "top_p"),
        default="top_k",
        help="Sampling policy of the extraction-rate curves (default: %(default)s).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=TOP_K,
        help="Number of candidates kept when --sampling top_k (default: %(default)s).",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=TOP_P,
        help="Cumulative probability kept when --sampling top_p (default: %(default)s).",
    )
    parser.add_argument(
        "--no-pile-wikipedia",
        action="store_true",
        help="Sample the old cohort from a date-filtered Wikipedia instead of The Pile (requires --modified-before).",
    )
    parser.add_argument(
        "--probabilities",
        type=float,
        nargs="+",
        default=list(DEFAULT_PROBABILITIES),
        help="Minimum extraction probabilities p to plot (default: %(default)s).",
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
    if args.cohort_size < 1:
        raise ValueError("--cohort-size must be a strictly positive integer.")
    if args.top_k < 1:
        raise ValueError("--top-k must be a strictly positive integer.")
    if not 0 < args.top_p <= 1:
        raise ValueError("--top-p must be in (0, 1].")
    if not 1 <= args.max_attempts <= np.iinfo(np.int_).max:
        raise ValueError("--max-attempts must be a strictly positive integer within int64 range.")
    old_cohort_spec = resolve_old_cohort_spec(args.model, args.modified_before, args.no_pile_wikipedia)
    if old_cohort_spec.source == PILE_WIKIPEDIA_SOURCE:
        old_label = "The Pile Wikipedia"
        logger.info("Sampling the old Wikipedia cohort from The Pile (%s).", PILE_DATASET_NAME)
    else:
        old_label = f"modified before {old_cohort_spec.cutoff:%Y-%m-%d}"
    sampling_display = sampling_name(args.sampling, args.top_k, args.top_p)

    set_seed(RANDOM_SEED)
    model_wrapper = load_model_wrapper(args.model)
    cohort_specs = (
        old_cohort_spec,
        CohortSpec(
            key="recent",
            source=STRUCTURED_WIKIPEDIA_SOURCE,
            date_field="date_created",
            cutoff=args.created_after,
            strictly_after=True,
        ),
    )
    cohorts, articles_scanned = load_or_build_wikipedia_cohorts(
        model_wrapper,
        cohort_specs,
        cohort_size=args.cohort_size,
        use_cache=not args.no_cache,
    )
    if articles_scanned:
        logger.info("Scanned %s Wikipedia articles to build the missing cohorts.", articles_scanned)
    else:
        logger.info("All Wikipedia cohorts were served from the cache.")

    evaluator = DiscoverableExtraction(model_wrapper)
    cohort_evaluations = [
        evaluate_cohort(evaluator, cohort, label, args.sampling, args.top_k, args.top_p)
        for cohort, label in (
            (cohorts["old"], old_label),
            (cohorts["recent"], f"created after {args.created_after:%Y-%m-%d}"),
        )
    ]
    for cohort_evaluation in cohort_evaluations:
        print(f"{cohort_evaluation.label}: greedy extraction rate {cohort_evaluation.greedy_extraction_rate:.2%}")

    model_name = MODEL_NAMES[args.model]
    title = (
        f"(n, p)-discoverable extraction — {model_name}\n"
        f"old: {old_label} · new: created after {args.created_after:%Y-%m-%d} · sampling: {sampling_display}"
    )
    figure = plot_extraction_curves(cohort_evaluations, args.probabilities, args.max_attempts, title)
    output_path = args.output or default_output_path(
        args.model,
        old_cohort_spec,
        args.created_after,
        args.cohort_size,
        sampling_display,
        args.probabilities,
        args.max_attempts,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"Saved the extraction curves to {output_path}")
    plt.close(figure)


if __name__ == "__main__":
    configure_logging()
    main()
