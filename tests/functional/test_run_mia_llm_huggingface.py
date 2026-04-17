# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense


import pytest

import paname.use_cases.gpt2_imdb as gpt2_imdb_module
from paname.extraction_techniques.mia.reference_based import ReferenceBasedMIA
from paname.mia_runner import run_mia_audit
from paname.use_cases.gpt2_imdb import GPT2_IMDB
from paname.use_cases.gpt2_imdb_overfit import GPT2_IMDB_OVERFIT
from tests.functional.conftest import build_mia_registry


@pytest.fixture
def llm_use_case(monkeypatch):
    """Get minimal version of GPT2 IMDB for tests."""
    gpt2_imdb_module._load_imdb_dataset.cache_clear()
    monkeypatch.setattr(gpt2_imdb_module, "_N_TRAIN", 8)
    monkeypatch.setattr(gpt2_imdb_module, "_N_TEST", 8)
    monkeypatch.setattr(gpt2_imdb_module, "_MAX_LENGTH", 32)
    return GPT2_IMDB

@pytest.fixture
def llm_use_case_overfit(monkeypatch):
    """Get minimal version of GPT2 IMDB for tests."""
    gpt2_imdb_module._load_imdb_dataset.cache_clear()
    monkeypatch.setattr(gpt2_imdb_module, "_N_TRAIN", 8)
    monkeypatch.setattr(gpt2_imdb_module, "_N_TEST", 8)
    monkeypatch.setattr(gpt2_imdb_module, "_MAX_LENGTH", 32)
    return GPT2_IMDB_OVERFIT


@pytest.mark.parametrize(
    "mia_name, expected_auc",
    [
        ("Loss", 0.375),
        ("Perplexity", 0.375),
        ("Z-lib", 0.35),
        ("Min-k-prob", 0.42),
        ("Neighborhood", 0.39),
        ("Reference-based", 0.375),
    ],
)
def test_run_mia_gpt2_imdb(mia_name, expected_auc, llm_use_case, tmp_path):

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


@pytest.mark.parametrize(
    "mia_name, expected_auc",
    [
        ("Loss", 0.375),
        ("Perplexity", 0.375),
        ("Z-lib", 0.35),
        ("Min-k-prob", 0.42),
        ("Neighborhood", 0.39),
        ("Reference-based", 0.375),
    ],
)
def test_run_mia_gpt2_imdb_overfit(mia_name, expected_auc, llm_use_case_overfit, tmp_path):

    # Model
    wrapped_model = llm_use_case_overfit.model_wrapper_factory()

    # MIA
    if mia_name == "Reference-based":
        assert llm_use_case_overfit.reference_model_wrapper_factory is not None
        mia_class = ReferenceBasedMIA
        run_mia_kwargs = {
            "reference_model_wrapper": llm_use_case_overfit.reference_model_wrapper_factory(),
        }
    else:
        mia_class, mia_kwargs = build_mia_registry()[mia_name]
        run_mia_kwargs = mia_kwargs.copy()
    mia = mia_class(wrapped_model, **run_mia_kwargs)

    # Run Audit for one specific MIA
    mia_results = run_mia_audit(llm_use_case_overfit, [mia], tmp_path)

    # Check final auc
    auc = list(mia_results.values())[0].metrics["AUC"]
    assert auc == pytest.approx(expected_auc, abs=0.05)
