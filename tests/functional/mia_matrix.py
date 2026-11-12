# SPDX-FileCopyrightText: 2026 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Explicit compatibility for the attack × wrapper functional-test matrix.

Keep backend availability separate from signal compatibility. Incompatible pairs
are collected with a reason, before any model or dataset is loaded.
"""

from dataclasses import dataclass
from itertools import product
from typing import Literal

import pytest

from paname.extraction_techniques.mia.hop_skip_jump import MultiTargetHSJA
from paname.scripts.run_mia import MIA_REGISTRY


@dataclass(frozen=True)
class WrapperCase:
    name: str
    methods: frozenset[str]
    data: Literal["numeric", "text", "tokens", "images"]
    downloads: bool = False
    cuda: bool = False


_LOSS = frozenset({"get_loss"})
_CLASSIFICATION = _LOSS | {"get_logits", "get_true_labels", "get_predicted_labels"}
_CAUSAL = _LOSS | {"get_causal_logprobs"}
_HF = _LOSS | {"get_logits", "get_loss_gradient_wrt_last_layer"}
WRAPPERS = (
    WrapperCase("sklearn-classifier", _CLASSIFICATION, "numeric"),
    WrapperCase("sklearn-regressor", _LOSS, "numeric"),
    WrapperCase("torch-classifier", _CLASSIFICATION | {"get_loss_gradient_wrt_last_layer"}, "numeric"),
    WrapperCase("onnx-classifier", _LOSS | {"get_logits"}, "numeric"),
    WrapperCase("hf-causal", _HF | {"get_causal_logprobs"}, "text", downloads=True),
    WrapperCase("hf-masked", _HF, "text", downloads=True),
    WrapperCase("hf-token-classification", _HF, "tokens", downloads=True),
    WrapperCase("gguf", _CAUSAL, "text", downloads=True),
    WrapperCase("vllm", _CAUSAL, "text", downloads=True, cuda=True),
    WrapperCase("api", _CAUSAL, "text", downloads=True),
    WrapperCase("diffusion", frozenset({"generate_images"}), "images", downloads=True),
)

# Use the production registry, including its configured defaults. HSJA is the
# existing legacy attack, which currently is not exposed through the CLI registry.
ATTACKS = dict(MIA_REGISTRY) | {"HopSkipJump": (MultiTargetHSJA, {})}
REQUIRED_METHODS = {
    "Loss": _LOSS,
    "Gradient": frozenset({"get_loss_gradient_wrt_last_layer"}),
    "Reference-based": _LOSS,
    "Perplexity": frozenset({"get_causal_logprobs"}),
    "Z-lib": frozenset({"get_causal_logprobs"}),
    "Min-k-prob": frozenset({"get_causal_logprobs"}),
    "Neighborhood": _CAUSAL,
    "NoiseLabelOnly": frozenset({"get_true_labels", "get_predicted_labels"}),
    # The learned attacks accept LossExtractor, so they also apply to regressors
    # and language models without exposing a huge sequence × vocabulary feature.
    "direct-attack-model": _LOSS,
    "shadow-attack-model": _LOSS,
    "LiRA": frozenset({"get_logits", "get_true_labels"}),
    "RMIA": frozenset({"get_logits", "get_true_labels"}),
    "HopSkipJump": frozenset({"get_predicted_labels"}),
}


def incompatibility(attack: str, wrapper: WrapperCase) -> str | None:
    missing = REQUIRED_METHODS[attack] - wrapper.methods
    if missing:
        return "Wrapper does not provide " + ", ".join(sorted(missing))
    if attack == "Neighborhood" and wrapper.data != "text":
        return "Neighborhood requires text inputs"
    if attack in {"NoiseLabelOnly", "HopSkipJump"} and wrapper.data != "numeric":
        return "This perturbation attack requires numeric inputs"
    return None


def matrix_parameters(*, transductive: bool = False) -> list:
    attacks = ("LiRA", "RMIA") if transductive else tuple(ATTACKS)
    parameters = []
    for wrapper, attack in product(WRAPPERS, attacks):
        marks = []
        if wrapper.downloads or attack == "Neighborhood":
            marks.append(pytest.mark.huggingface)
        if wrapper.cuda:
            marks.append(pytest.mark.accelerate)
        if reason := incompatibility(attack, wrapper):
            marks.append(pytest.mark.skip(reason=reason))
        elif attack == "HopSkipJump":
            marks.append(
                pytest.mark.xfail(
                    strict=True,
                    raises=ValueError,
                    reason="Existing HSJA input-contract bug: binary search assumes 4D images for tabular batches; "
                    "tracked for a separate fix as agreed in MR !260",
                )
            )
        parameters.append(pytest.param(attack, wrapper, marks=marks, id=f"{wrapper.name}-{attack}"))
    return parameters
