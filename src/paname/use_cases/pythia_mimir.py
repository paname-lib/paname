# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Pythia + MIMIR use cases.

Pre-configured `PanameUseCase` instances that pair a Pythia target model
with a MIMIR subset (members = The Pile training data, non-members = held-out).

Defaults to Pythia-70m for low-RAM iteration; bump `_MODEL_NAME` to a larger
checkpoint (pythia-2.8b, pythia-6.9b) for more realistic MIA signal.
"""

from paname.io.dataset import MIADataset
from paname.io.mimir_dataset import load_mimir_split
from paname.signal_extraction.model_wrappers.huggingface_lm import HuggingfaceCausalLMWrapper
from paname.use_cases.base import PanameUseCase
from paname.use_cases.huggingface_text_helpers import (
    huggingface_dataloader_builder,
    load_causal_language_model_and_tokenizer,
)


_MODEL_NAME = "EleutherAI/pythia-70m"
_MAX_LENGTH = 512
_N_SAMPLES_PER_CLASS = 50


def _load_model_wrapper() -> HuggingfaceCausalLMWrapper:
    model, tokenizer = load_causal_language_model_and_tokenizer(_MODEL_NAME, model_max_length=_MAX_LENGTH)
    return HuggingfaceCausalLMWrapper(model, tokenizer=tokenizer)


def _make_mimir_use_case(subset: str, name_suffix: str) -> PanameUseCase:
    def _audit_dataset_factory() -> MIADataset:
        return load_mimir_split(subset=subset, n_samples=_N_SAMPLES_PER_CLASS)

    return PanameUseCase(
        name=f"mimir_{name_suffix}_{_MODEL_NAME}",
        model_wrapper_factory=_load_model_wrapper,
        audit_dataset_factory=_audit_dataset_factory,
        dataloader_builder=huggingface_dataloader_builder,
        target_model_name=_MODEL_NAME,
    )


PYTHIA_MIMIR_PILE_CC = _make_mimir_use_case("pile_cc", "pile_cc")
PYTHIA_MIMIR_WIKIPEDIA = _make_mimir_use_case("wikipedia_(en)", "wikipedia")
PYTHIA_MIMIR_ARXIV = _make_mimir_use_case("arxiv", "arxiv")
