# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT


import pytest

from paname.mia_runner import run_mia_audit
from paname.use_cases.gpt2_wikitext import GPT2_WIKITEXT
from paname.use_cases.gpt2_imdb import GPT2_IMDB
from tests.functional.conftest import MIA_REGISTRY


@pytest.fixture
def llm_use_case():
    return GPT2_IMDB


@pytest.mark.parametrize(
    "mia_name",
    [
        ("Loss"),
        ("Reference-based"),
        ("Perplexity"),
        ("Z-lib"),
        ("Min-k-prob"),
        ("Neighborhood"),
    ],
)
def test_run_mia(mia_name, llm_use_case, tmp_path):

    # Model
    wrapped_model = llm_use_case.model_wrapper_factory()

    # MIA
    mia_class, mia_kwargs = MIA_REGISTRY[mia_name]
    run_mia_kwargs = mia_kwargs.copy()
    mia = mia_class(wrapped_model, **run_mia_kwargs)

    # Run Audit for one specific MIA
    mia_results = run_mia_audit(llm_use_case, [mia], tmp_path)

    # Check final auc
    auc = list(mia_results.values())[0].metrics["AUC"]
    print(auc)
    assert 0 < auc < 1
