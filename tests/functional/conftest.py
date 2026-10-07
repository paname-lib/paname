# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

import random
from typing import Any, Literal, TypeVar

import pytest
import torch
from transformers import set_seed

from paname.extraction_techniques.mia.base import AbstractMIA, BatchT, SignalBasedAbstractMIA
from paname.extraction_techniques.mia.lira import LiRA
from paname.extraction_techniques.mia.loss import LossMIA
from paname.extraction_techniques.mia.min_k_prob import MinKProbMIA
from paname.extraction_techniques.mia.neighborhood import NeighborhoodMIA
from paname.extraction_techniques.mia.noise_label_only import NoiseLabelOnlyMIA
from paname.extraction_techniques.mia.perplexity import PerplexityMIA
from paname.extraction_techniques.mia.reference_based import ReferenceBasedMIA
from paname.extraction_techniques.mia.rmia import RMIA
from paname.extraction_techniques.mia.shokri2017 import DirectAttackModelMIA, ShadowAttackModelMIA
from paname.extraction_techniques.mia.zlib import ZlibMIA
from paname.perturbators.text_neighbors import TextNeighborPerturbator
from paname.signal_extraction.extractors import LogitsExtractor
from paname.typing import DataT
from use_cases.gpt2_wikitext import _load_model_wrapper as load_gpt2


ModelWrapperT = TypeVar("ModelWrapperT")

_RANDOM_STATE = 42


@pytest.fixture(autouse=True)
def seed():
    set_seed(_RANDOM_STATE)
    random.seed(_RANDOM_STATE)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


MIAName = Literal[
    "Loss",
    "Reference-based",
    "Perplexity",
    "Z-lib",
    "Min-k-prob",
    "direct-attack-model",
    "shadow-attack-model",
    "LiRA",
    "RMIA",
    "NoiseLabelOnlyMIA",
    "Neighborhood",
]

MiaRegistry = dict[
    MIAName,
    tuple[
        type[AbstractMIA[ModelWrapperT, BatchT]] | type[SignalBasedAbstractMIA[ModelWrapperT, DataT]], dict[str, Any]
    ],
]


def build_mia_registry() -> MiaRegistry:
    """Build registry lazily to avoid heavy model/tokenizer loading at import time."""
    return {
        # Simple score based attacks
        "Loss": (LossMIA, {}),
        # LLM-only score based attacks
        "Perplexity": (PerplexityMIA, {}),
        "Z-lib": (ZlibMIA, {}),
        "Min-k-prob": (MinKProbMIA, {"k": 10}),
        # LLM-only : user instantiates directly its reference model for now (e.g. open source model sufficiently close
        # to the target model to feel relevant).
        "Reference-based": (ReferenceBasedMIA, {"reference_model_wrapper": load_gpt2()}),
        # Attack Model (w Shadow Models)
        "shadow-attack-model": (ShadowAttackModelMIA, {"signal_extractor": LogitsExtractor()}),
        "direct-attack-model": (DirectAttackModelMIA, {"signal_extractor": LogitsExtractor()}),
        # Likelihood test (w Shadow Models)
        "LiRA": (LiRA, {}),
        "RMIA": (RMIA, {}),
        # Perturbation based for tensor Data (torch or numpy for now)
        "NoiseLabelOnlyMIA": (NoiseLabelOnlyMIA, {}),
        "Neighborhood": (
            NeighborhoodMIA,
            {
                "custom_neighbor_generator": TextNeighborPerturbator(
                    seed=_RANDOM_STATE,
                    model_name="google/bert_uncased_L-2_H-128_A-2",
                    num_neighbors=5,
                    max_tokens_to_mask=5,
                )
            },
        ),
    }
