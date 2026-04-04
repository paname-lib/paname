# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT


from typing import Any, Literal

import pytest

from paname.extraction_techniques.mia.base import AbstractMIA, BatchT
from paname.extraction_techniques.mia.loss import LossMIA
from paname.extraction_techniques.mia.min_k_prob import MinKProbMIA
from paname.extraction_techniques.mia.perplexity import PerplexityMIA
from paname.extraction_techniques.mia.zlib import ZlibMIA
from paname.mia_runner import run_mia_audit
from paname.use_cases.gpt2_wikitext import GPT2_WIKITEXT


MIAName = Literal[
    # Simple score based attacks
    "Loss",
    # Simple score based attacks (LLM only)
    "Perplexity",
    "Z-lib",
    "Min-k-prob",
    # Attack Model (w Shadow Models)
    "shadow-attack-model",
    # Likelihood test (w Shadow Models)
    "LiRA",
    "RMIA",
]

MiaRegistry = dict[MIAName, tuple[type[AbstractMIA[BatchT]], dict[str, Any]]]
LLM_MIA_REGISTRY: MiaRegistry = {
    "Loss": (LossMIA, {}),
    "Perplexity": (PerplexityMIA, {}),
    "Z-lib": (ZlibMIA, {}),
    "Min-k-prob": (MinKProbMIA, {"k": 10}),
    # "shadow-attack-model": (ShadowAttackModelMIA, {}),
    # "LiRA": (LiRA, {}),
    # "RMIA": (RMIA, {}),
}


@pytest.fixture
def llm_use_case():
    return GPT2_WIKITEXT


@pytest.mark.parametrize(
    "mia_name",
    [
        ("Loss"),
        ("Perplexity"),
        ("Z-lib"),
        ("Min-k-prob"),
    ],
)
def test_run_mia(mia_name, llm_use_case, tmp_path):

    # Model
    wrapped_model = llm_use_case.model_wrapper_factory()

    # MIA
    mia_class, mia_kwargs = LLM_MIA_REGISTRY[mia_name]
    run_mia_kwargs = mia_kwargs.copy()
    mia = mia_class(wrapped_model, **run_mia_kwargs)

    # Run Audit for one specific MIA
    mia_results = run_mia_audit(llm_use_case, [mia], tmp_path)

    # Check final auc
    auc = list(mia_results.values())[0].metrics["AUC"]
    print(auc)
    assert 0 < auc < 1
