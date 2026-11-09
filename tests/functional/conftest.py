# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Shared determinism and attack defaults for functional tests."""

import random
from typing import Any, Literal, cast

import pytest
import torch
from transformers import set_seed

from paname.extraction_techniques.mia.base import AbstractMIA
from paname.perturbators.text_neighbors import TextNeighborPerturbator
from paname.scripts.run_mia import MIA_REGISTRY
from paname.scripts.run_mia import MIAName as RegisteredMIAName


_RANDOM_STATE = 42
MIAName = RegisteredMIAName | Literal["NoiseLabelOnlyMIA"]
MiaRegistryEntry = tuple[type[AbstractMIA], dict[str, Any]]


@pytest.fixture(autouse=True)
def seed():
    set_seed(_RANDOM_STATE)
    random.seed(_RANDOM_STATE)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build_mia_registry(name: MIAName) -> MiaRegistryEntry:
    """Reuse production attacks; retain small settings for the AUC regressions."""
    registry_name = cast(RegisteredMIAName, "NoiseLabelOnly" if name == "NoiseLabelOnlyMIA" else name)
    attack_class, defaults = MIA_REGISTRY[registry_name]
    kwargs = defaults.copy()
    if name == "Neighborhood":
        kwargs.update(
            custom_neighbor_perturbator=TextNeighborPerturbator(
                seed=_RANDOM_STATE,
                model_name="google/bert_uncased_L-2_H-128_A-2",
                max_tokens_to_mask=5,
            ),
            num_neighbor=5,
        )
    return attack_class, kwargs
