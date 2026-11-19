# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Wrapper around target models to abstract signal computation.

Concrete wrappers are re-exported here so consumers can rely on a single import
point:  ``from paname.signal_extraction.model_wrappers import ONNXWrapper``.

Wrappers that rely on *optional* dependencies (onnx, diffusers, llama-cpp, vllm)
are resolved lazily via module-level ``__getattr__`` (PEP 562): importing this
package never fails when an extra is missing, and accessing such a wrapper
without the installed extra raises the same clear ``ImportError`` as the module
itself (see each module's guard). ``TYPE_CHECKING`` keeps their types visible to
static checkers without any runtime import.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

from paname.signal_extraction.model_wrappers.huggingface_lm import (
    HuggingfaceCausalLMWrapper,
    HuggingfaceMaskedLMWrapper,
)
from paname.signal_extraction.model_wrappers.huggingface_token_classification import (
    HuggingfaceTokenClassificationWrapper,
)
from paname.signal_extraction.model_wrappers.openai_api_lm import OpenAICompatibleLLMWrapper
from paname.signal_extraction.model_wrappers.scikit_learn import (
    ScikitClassifierWrapper,
    ScikitRegressorWrapper,
)
from paname.signal_extraction.model_wrappers.torch_classifier import TorchClassifierWrapper


if TYPE_CHECKING:
    # Redundant aliases signal an intentional re-export to ruff (`F401`).
    from paname.signal_extraction.model_wrappers.diffusers import (
        DiffusersTextToImageWrapper as DiffusersTextToImageWrapper,
    )
    from paname.signal_extraction.model_wrappers.gguf_lm import GGUFModelWrapper as GGUFModelWrapper
    from paname.signal_extraction.model_wrappers.onnx import ONNXWrapper as ONNXWrapper
    from paname.signal_extraction.model_wrappers.vllm_offline_lm import (
        VllmModelWrapper as VllmModelWrapper,
    )


# Optional wrappers, resolved lazily so that importing this package never
# requires the optional dependency to be installed. The value is the name of the
# module (same package) exposing the class.
_OPTIONAL_WRAPPERS: dict[str, str] = {
    "ONNXWrapper": "onnx",
    "DiffusersTextToImageWrapper": "diffusers",
    "GGUFModelWrapper": "gguf_lm",
    "VllmModelWrapper": "vllm_offline_lm",
}

__all__ = [
    # Concrete wrappers on core dependencies.
    "HuggingfaceCausalLMWrapper",
    "HuggingfaceMaskedLMWrapper",
    "HuggingfaceTokenClassificationWrapper",
    "OpenAICompatibleLLMWrapper",
    "ScikitClassifierWrapper",
    "ScikitRegressorWrapper",
    "TorchClassifierWrapper",
    # Concrete wrappers on optional dependencies (lazy).
    "DiffusersTextToImageWrapper",
    "GGUFModelWrapper",
    "ONNXWrapper",
    "VllmModelWrapper",
]


def __getattr__(name: str) -> Any:
    """Lazily resolve wrappers backed by optional dependencies.

    This lets ``from ...model_wrappers import ONNXWrapper`` work when the extra
    is installed, and propagate the module's friendly extra-specific ``ImportError``
    otherwise — without making the whole package import fail at import time.
    """
    module_name = _OPTIONAL_WRAPPERS.get(name)
    if module_name is not None:
        module = importlib.import_module(f"{__name__}.{module_name}")
        return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    """Include lazy optional wrappers in completion/dir(), sorted."""
    return sorted(set(globals()) | set(_OPTIONAL_WRAPPERS))
