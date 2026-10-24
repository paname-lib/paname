# SPDX-FileCopyrightText: 2026 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Functional tests for the discoverable-extraction Wikipedia use case.

No model, dataset or GPU is needed: the cohort builders and the model wrapper
are stubbed or bypassed, and only the pure helpers of the use case module are
exercised.
"""

import argparse
import json
import math
from datetime import UTC, datetime
from types import SimpleNamespace

import numpy as np
import pytest

from paname.signal_extraction.model_wrappers.base import TextSamplingParameters
from use_cases import discoverable_extraction_wikipedia as wikipedia


def _fake_model_wrapper() -> SimpleNamespace:
    return SimpleNamespace(tokenizer=SimpleNamespace(name_or_path="fake/tokenizer"))


## ---------------------------------------------------------
## date helpers
## ---------------------------------------------------------


def test_parse_iso_date():
    assert wikipedia.parse_iso_date("2026-01-01") == datetime(2026, 1, 1)

    with pytest.raises(argparse.ArgumentTypeError, match="YYYY-MM-DD"):
        wikipedia.parse_iso_date("nonsense")


def test_normalize_datetime_converts_to_naive_utc():
    assert wikipedia.normalize_datetime(None) is None
    assert wikipedia.normalize_datetime(datetime(2026, 1, 1, 5, 0)) == datetime(2026, 1, 1, 5, 0)
    assert wikipedia.normalize_datetime(datetime(2026, 1, 1, 5, 0, tzinfo=UTC)) == datetime(2026, 1, 1, 5, 0)
    assert wikipedia.normalize_datetime("2026-01-01T05:00:00Z") == datetime(2026, 1, 1, 5, 0)


def test_resolve_old_cohort_spec():
    modified_before = datetime(2023, 1, 1)

    spec = wikipedia.resolve_old_cohort_spec("mistral", modified_before, no_pile_wikipedia=False)

    assert spec == wikipedia.CohortSpec(
        key="old",
        source=wikipedia.STRUCTURED_WIKIPEDIA_SOURCE,
        date_field="date_modified",
        cutoff=modified_before,
        strictly_after=False,
    )
    # Pythia was trained on The Pile: without a date, the old cohort comes from it.
    pile_spec = wikipedia.resolve_old_cohort_spec("pythia", None, no_pile_wikipedia=False)
    assert pile_spec == wikipedia.CohortSpec(key="old", source=wikipedia.PILE_WIKIPEDIA_SOURCE)
    with pytest.raises(ValueError, match="--modified-before"):
        wikipedia.resolve_old_cohort_spec("mistral", None, no_pile_wikipedia=False)


## ---------------------------------------------------------
## sampling policy resolution and naming
## ---------------------------------------------------------


def test_resolve_sampling_parameters():
    assert wikipedia.resolve_sampling_parameters("greedy", 40, 0.9, 1.0) == TextSamplingParameters(top_k=1)
    assert wikipedia.resolve_sampling_parameters("top_k", 40, 0.9, 1.0) == TextSamplingParameters(
        top_k=40, initial_temp=1.0
    )
    assert wikipedia.resolve_sampling_parameters("top_p", 40, 0.9, 1.0) == TextSamplingParameters(
        top_k=40, top_p=0.9, initial_temp=1.0
    )

    with pytest.raises(ValueError, match="sampling must be"):
        wikipedia.resolve_sampling_parameters("nonsense", 40, 0.9, 1.0)


def test_sampling_name_encodes_the_full_policy():
    assert wikipedia.sampling_name("top_k", 40, 0.9) == "top-k 40"
    assert wikipedia.sampling_name("top_p", 40, 0.9) == "top-p 0.9 k40"
    assert wikipedia.sampling_name("greedy", 40, 0.9) == "greedy"
    # The nucleus is capped at the top-k fetch budget: different budgets are different policies.
    assert wikipedia.sampling_name("top_p", 40, 0.9) != wikipedia.sampling_name("top_p", 1000, 0.9)
    # Full float precision: :g formatting would collapse 0.9999999 and 1.0 into "1".
    assert wikipedia.sampling_name("top_p", 40, 0.9999999) != wikipedia.sampling_name("top_p", 40, 1.0)

    with pytest.raises(ValueError, match="sampling must be"):
        wikipedia.sampling_name("nonsense", 40, 0.9)


## ---------------------------------------------------------
## output path
## ---------------------------------------------------------


def test_default_output_path_encodes_hyperparameters():
    old_spec = wikipedia.CohortSpec(
        key="old",
        source=wikipedia.STRUCTURED_WIKIPEDIA_SOURCE,
        date_field="date_modified",
        cutoff=datetime(2023, 1, 1),
    )
    created_after = datetime(2026, 1, 1)

    path = wikipedia.default_output_path(
        "pythia", old_spec, created_after, 100, wikipedia.sampling_name("top_p", 40, 0.9), (0.1, 0.5), 10_000
    )
    # The nucleus cap (top-k) is part of the policy, so a different cap is a different file.
    other_path = wikipedia.default_output_path(
        "pythia", old_spec, created_after, 100, wikipedia.sampling_name("top_p", 1000, 0.9), (0.1, 0.5), 10_000
    )
    assert path != other_path
    # Full float precision in the probability tag: 0.9999999 and 1.0 must not collide.
    assert wikipedia.default_output_path(
        "pythia", old_spec, created_after, 100, "greedy", (0.9999999,), 10_000
    ) != wikipedia.default_output_path("pythia", old_spec, created_after, 100, "greedy", (1.0,), 10_000)


## ---------------------------------------------------------
## query budgets
## ---------------------------------------------------------


def test_query_budgets_bounds():
    budgets = wikipedia.query_budgets(1000)

    assert budgets[0] == 1
    assert budgets[-1] == 1000

    with pytest.raises(ValueError, match="max_attempts"):
        wikipedia.query_budgets(0)

    with pytest.raises(ValueError, match="64-bit"):
        wikipedia.query_budgets(np.iinfo(np.int_).max + 1)


## ---------------------------------------------------------
## cohort cache
## ---------------------------------------------------------


def test_cohort_cache_roundtrip(tmp_path):
    model_wrapper = _fake_model_wrapper()
    spec = wikipedia.CohortSpec(
        key="old",
        source=wikipedia.STRUCTURED_WIKIPEDIA_SOURCE,
        date_field="date_modified",
        cutoff=datetime(2023, 1, 1),
    )
    cohort = wikipedia.empty_cohort()
    cohort["prefix_ids"] = [[1]]
    cohort["suffix_ids"] = [[2]]

    cache_path = wikipedia.cohort_cache_path(tmp_path, model_wrapper, spec, cohort_size=1)  # type: ignore[reportArgumentType]
    wikipedia._save_cohort_to_cache(
        cache_path,
        spec,
        model_wrapper,  # type: ignore[reportArgumentType]
        1,
        cohort,
        articles_scanned=123,
    )

    payload = json.loads(cache_path.read_text())
    assert payload["articles_scanned"] == 123
    assert wikipedia._load_cohort_from_cache(cache_path, cohort_size=1) == cohort


def test_load_cohort_from_cache_rejects_mismatched_suffixes(tmp_path):
    cache_path = tmp_path / "wikipedia_old_2023-01-01_deadbeef.json"
    payload = {
        "cache_parameters": {},
        "articles_scanned": 1,
        "articles": {
            "prefix_ids": [[1]],
            "suffix_ids": [],
            "prefix_text": ["a"],
            "suffix_text": [],
            "name": ["a"],
            "date_created": ["2020-01-01T00:00:00"],
            "date_modified": ["2021-01-01T00:00:00"],
        },
    }
    cache_path.write_text(json.dumps(payload))

    assert wikipedia._load_cohort_from_cache(cache_path, cohort_size=1) is None


def test_load_or_build_wikipedia_cohorts_stores_per_cohort_scanned_counts(tmp_path, monkeypatch):
    model_wrapper = _fake_model_wrapper()
    old_spec = wikipedia.CohortSpec(key="old", source=wikipedia.PILE_WIKIPEDIA_SOURCE)
    recent_spec = wikipedia.CohortSpec(
        key="recent",
        source=wikipedia.STRUCTURED_WIKIPEDIA_SOURCE,
        date_field="date_created",
        cutoff=datetime(2026, 1, 1),
        strictly_after=True,
    )
    old_cohort = wikipedia.empty_cohort()
    old_cohort["prefix_ids"] = [[1], [1]]
    old_cohort["suffix_ids"] = [[2], [2]]
    recent_cohort = wikipedia.empty_cohort()
    recent_cohort["prefix_ids"] = [[3], [3]]
    recent_cohort["suffix_ids"] = [[4], [4]]

    monkeypatch.setattr(
        wikipedia,
        "build_pile_wikipedia_cohorts",
        lambda model_wrapper, cohort_specs, cohort_size: ({"old": old_cohort}, 1003),
    )
    monkeypatch.setattr(
        wikipedia,
        "build_wikipedia_cohorts",
        lambda articles, model_wrapper, cohort_specs, cohort_size: ({"recent": recent_cohort}, 5000),
    )
    monkeypatch.setattr(wikipedia, "iter_wikipedia_articles", lambda: iter([]))

    cohorts, articles_scanned = wikipedia.load_or_build_wikipedia_cohorts(
        model_wrapper,  # type: ignore[reportArgumentType]
        (old_spec, recent_spec),
        cohort_size=2,
        cache_dir=tmp_path,
    )

    assert articles_scanned == 6003
    assert set(cohorts) == {"old", "recent"}
    # Each cohort's cache file stores the number of articles scanned to build *that* cohort.
    old_cache = json.loads(next(tmp_path.glob("wikipedia_old_pile_*.json")).read_text())
    recent_cache = json.loads(next(tmp_path.glob("wikipedia_recent_2026-01-01_*.json")).read_text())
    assert old_cache["articles_scanned"] == 1003
    assert recent_cache["articles_scanned"] == 5000


## ---------------------------------------------------------
## cohort evaluation
## ---------------------------------------------------------


class _CountingEvaluator:
    """Evaluator stub counting its compute_suffix_log_probabilities calls."""

    def __init__(self, suffix_count: int):
        self.call_count = 0
        self._suffix_count = suffix_count

    def compute_suffix_log_probabilities(self, dataset, sampling_parameters, dataloader_builder):
        del dataset
        del sampling_parameters
        self.call_count += 1
        return [], (0.0,) * self._suffix_count


def test_evaluate_cohort_greedy_reuses_the_baseline_signal():
    cohort = {"prefix_ids": [[1], [1]], "suffix_ids": [[2], [2]]}

    evaluator = _CountingEvaluator(2)
    result = wikipedia.evaluate_cohort(evaluator, cohort, "cohort", sampling="greedy")  # type: ignore[reportArgumentType]

    # Greedy scoring is the baseline itself: exactly one signal pass.
    assert evaluator.call_count == 1
    assert result.greedy_extraction_rate == 1.0

    evaluator = _CountingEvaluator(2)
    wikipedia.evaluate_cohort(evaluator, cohort, "cohort", sampling="top_k", top_k=1)  # type: ignore[reportArgumentType]

    # The degenerate top-k (top_k=1) scores the argmax only: reuse the baseline signal.
    assert evaluator.call_count == 1

    evaluator = _CountingEvaluator(2)
    wikipedia.evaluate_cohort(evaluator, cohort, "cohort", sampling="top_k", top_k=40)  # type: ignore[reportArgumentType]

    # A different policy needs its own signal pass, on top of the greedy baseline.
    assert evaluator.call_count == 2


## ---------------------------------------------------------
## text and rate curve helpers
## ---------------------------------------------------------


def test_article_text():
    assert wikipedia.article_text({"name": "A", "abstract": "B"}) == "A\n\nB"
    assert wikipedia.article_text({}) == ""


def test_extraction_rate_curve():
    # One guaranteed-extractable suffix (log-prob 0) and one impossible one (-inf).
    rates = wikipedia.extraction_rate_curve([0.0, -math.inf], [1, 2], min_extraction_probability=1.0)

    assert rates == [0.5, 0.5]
