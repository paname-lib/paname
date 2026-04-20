# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Pre-built paname use cases.

Each constant is a `PanameUseCase` exposing factories for model wrapper,
audit dataset, and dataloader — pass it directly to `run_mia_audit`.
"""

from paname.use_cases.base import PanameUseCase
from paname.use_cases.gpt2_imdb import GPT2_IMDB
from paname.use_cases.gpt2_wikitext import GPT2_WIKITEXT
from paname.use_cases.pythia_mimir import (
    PYTHIA_MIMIR_ARXIV,
    PYTHIA_MIMIR_PILE_CC,
    PYTHIA_MIMIR_WIKIPEDIA,
)
from paname.use_cases.pythia_pile import PYTHIA_PILE


LLM_USE_CASES: list[PanameUseCase] = [
    GPT2_IMDB,
    GPT2_WIKITEXT,
    PYTHIA_PILE,
    PYTHIA_MIMIR_PILE_CC,
    PYTHIA_MIMIR_WIKIPEDIA,
    PYTHIA_MIMIR_ARXIV,
]

__all__ = [
    "GPT2_IMDB",
    "GPT2_WIKITEXT",
    "LLM_USE_CASES",
    "PYTHIA_MIMIR_ARXIV",
    "PYTHIA_MIMIR_PILE_CC",
    "PYTHIA_MIMIR_WIKIPEDIA",
    "PYTHIA_PILE",
]
