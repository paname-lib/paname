# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense


import pytest

import paname.use_cases.gpt2_imdb as gpt2_imdb_module
import paname.use_cases.gpt2_wikitext as gpt2_wikitext_module
from paname.extraction_techniques.mia.reference_based import ReferenceBasedMIA
from paname.mia_runner import run_mia_audit
from paname.use_cases.gpt2_imdb import GPT2_IMDB
from paname.use_cases.gpt2_imdb_overfit import GPT2_IMDB_OVERFIT
from paname.use_cases.gpt2_wikitext import GPT2_WIKITEXT
from tests.functional.conftest import build_mia_registry


def _run_mia_test(llm_use_case, mia_name, expected_auc, tmp_path):
    """Tests if a given MIA on a use case yield the expected auc +- 0.05"""

    # Model
    wrapped_model = llm_use_case.model_wrapper_factory()

    # MIA
    if mia_name == "Reference-based":
        assert llm_use_case.reference_model_wrapper_factory is not None
        mia_class = ReferenceBasedMIA
        run_mia_kwargs = {
            "reference_model_wrapper": llm_use_case.reference_model_wrapper_factory(),
        }
    else:
        mia_class, mia_kwargs = build_mia_registry()[mia_name]
        run_mia_kwargs = mia_kwargs.copy()
    mia = mia_class(wrapped_model, **run_mia_kwargs)

    # Run Audit for one specific MIA
    mia_results = run_mia_audit(llm_use_case, [mia], tmp_path)

    # Check final auc
    auc = list(mia_results.values())[0].metrics["AUC"]
    assert auc == pytest.approx(expected_auc, abs=0.05)


@pytest.fixture
def gpt2_imdb_use_case(monkeypatch):
    """Get minimal version of GPT2 IMDB for tests."""
    gpt2_imdb_module._load_imdb_dataset.cache_clear()
    monkeypatch.setattr(gpt2_imdb_module, "_N_MEMBERS", 8)
    monkeypatch.setattr(gpt2_imdb_module, "_N_NON_MEMBERS", 8)
    monkeypatch.setattr(gpt2_imdb_module, "_MAX_LENGTH", 32)
    return GPT2_IMDB


@pytest.fixture
def gpt2_imdb_overfit_use_case(monkeypatch):
    """Get minimal version of GPT2 IMDB for tests."""
    gpt2_imdb_module._load_imdb_dataset.cache_clear()
    monkeypatch.setattr(gpt2_wikitext_module, "_N_MEMBERS", 8)
    monkeypatch.setattr(gpt2_imdb_module, "_N_NON_MEMBERS", 8)
    monkeypatch.setattr(gpt2_imdb_module, "_MAX_LENGTH", 32)
    return GPT2_IMDB_OVERFIT


@pytest.fixture
def gpt2_wikitext_use_case(monkeypatch):
    """Get minimal version of GPT2 Wikitext for tests."""
    gpt2_wikitext_module._load_wikitext_texts.cache_clear()
    monkeypatch.setattr(gpt2_wikitext_module, "_N_MEMBERS", 8)
    monkeypatch.setattr(gpt2_wikitext_module, "_N_NON_MEMBERS", 8)
    monkeypatch.setattr(gpt2_wikitext_module, "_MAX_LENGTH", 32)
    return GPT2_WIKITEXT


@pytest.mark.parametrize(
    "use_case_fixture, mia_name, expected_auc",
    [
        ("gpt2_imdb_overfit_use_case", "Loss", 0.91),
        ("gpt2_imdb_overfit_use_case", "Perplexity", 0.91),
        ("gpt2_imdb_overfit_use_case", "Z-lib", 0.78),
        ("gpt2_imdb_overfit_use_case", "Min-k-prob", 0.95),
        ("gpt2_imdb_overfit_use_case", "Neighborhood", 0.76),
        ("gpt2_imdb_overfit_use_case", "Reference-based", 0.998),
    ],
)
def test_run_all_llm_mia_on_gpt2_imdb_overfit(use_case_fixture, mia_name, expected_auc, request, tmp_path):
    llm_use_case = request.getfixturevalue(use_case_fixture)
    _run_mia_test(llm_use_case, mia_name, expected_auc, tmp_path)


@pytest.mark.parametrize(
    "use_case_fixture, mia_name, expected_auc",
    [
        ("gpt2_imdb_use_case", "Perplexity", 0.375),
        ("gpt2_imdb_overfit_use_case", "Perplexity", 0.91),
    ],
)
def test_run_perplexity_mia_on_all_llm_use_cases(use_case_fixture, mia_name, expected_auc, request, tmp_path):
    llm_use_case = request.getfixturevalue(use_case_fixture)
    _run_mia_test(llm_use_case, mia_name, expected_auc, tmp_path)


""" UNUSED
        ("gpt2_imdb_use_case", "Loss", 0.375),
        ("gpt2_imdb_use_case", "Perplexity", 0.375),
        ("gpt2_imdb_use_case", "Z-lib", 0.35),
        ("gpt2_imdb_use_case", "Min-k-prob", 0.42),
        ("gpt2_imdb_use_case", "Neighborhood", 0.39),
        ("gpt2_imdb_use_case", "Reference-based", 0.375),
"""
