# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Unit tests for the lazy top-level re-exports of model wrappers.

The lazily resolved wrappers are backed by *optional* dependency extras
(onnx, diffusers, llama-cpp, vllm), which are not installed in the fast test
suite. These tests therefore stub ``importlib.import_module`` so they are
deterministic regardless of what extras are actually present.
"""

import importlib
from types import ModuleType

import pytest

from paname.signal_extraction import model_wrappers


_PACKAGE = "paname.signal_extraction.model_wrappers"

# (public wrapper name, submodule exposing it) for the optional wrappers.
_OPTIONAL_WRAPPERS: tuple[tuple[str, str], ...] = (
    ("ONNXWrapper", "onnx"),
    ("DiffusersTextToImageWrapper", "diffusers"),
    ("GGUFModelWrapper", "gguf_lm"),
    ("VllmModelWrapper", "vllm_offline_lm"),
)

# Concrete wrappers backed by core dependencies, expected as eager attributes.
_CORE_WRAPPERS: tuple[str, ...] = (
    "HuggingfaceCausalLMWrapper",
    "HuggingfaceMaskedLMWrapper",
    "HuggingfaceTokenClassificationWrapper",
    "OpenAICompatibleLLMWrapper",
    "ScikitClassifierWrapper",
    "ScikitRegressorWrapper",
    "TorchClassifierWrapper",
)


def _fake_backend_module(wrapper_name: str, submodule: str) -> ModuleType:
    """Build a stand-in for an optional wrapper module exposing ``wrapper_name``."""
    module = ModuleType(f"{_PACKAGE}.{submodule}")
    setattr(module, wrapper_name, object())
    return module


@pytest.fixture(autouse=True)
def clean_optional_attributes(monkeypatch):
    """Start each test from a module dict free of previously-resolved lazy wrappers.

    Module-level ``__getattr__`` is only reached when normal lookup fails, so this
    guarantees the lazy-path tests exercise ``__getattr__`` rather than reading a
    wrapper that could have been cached into ``vars(model_wrappers)``.
    """
    for wrapper_name, _ in _OPTIONAL_WRAPPERS:
        monkeypatch.delitem(vars(model_wrappers), wrapper_name, raising=False)


@pytest.mark.parametrize("wrapper_name,submodule", _OPTIONAL_WRAPPERS)
def test_optional_wrapper_resolved_lazily_from_its_module(monkeypatch, wrapper_name, submodule):
    """Attribute access resolves the wrapper by importing only its own submodule."""
    backend = _fake_backend_module(wrapper_name, submodule)
    imported_paths: list[str] = []

    def fake_import(module_name: str) -> ModuleType:
        imported_paths.append(module_name)
        return backend

    monkeypatch.setattr(importlib, "import_module", fake_import)

    result = getattr(model_wrappers, wrapper_name)

    assert result is getattr(backend, wrapper_name)
    assert imported_paths == [f"{_PACKAGE}.{submodule}"]


@pytest.mark.parametrize("wrapper_name", [name for name, _ in _OPTIONAL_WRAPPERS])
def test_optional_wrapper_propagates_import_error_when_backend_missing(monkeypatch, wrapper_name):
    """When the optional backend is unavailable, its ImportError must surface."""

    def fake_import(module_name: str) -> ModuleType:
        raise ImportError(f"`{module_name}` is not available")

    monkeypatch.setattr(importlib, "import_module", fake_import)

    with pytest.raises(ImportError, match=f"`{_PACKAGE}.*` is not available"):
        getattr(model_wrappers, wrapper_name)


def test_unknown_attribute_raises_attribute_error():
    missing = "DoesNotExist"
    with pytest.raises(AttributeError, match=missing):
        getattr(model_wrappers, missing)


@pytest.mark.parametrize("wrapper_name", [name for name, _ in _OPTIONAL_WRAPPERS])
def test_dir_lists_optional_wrappers(wrapper_name):
    """Optional wrappers appear in ``dir()`` (completion) without being resolved."""
    assert wrapper_name in dir(model_wrappers)


@pytest.mark.parametrize("wrapper_name", _CORE_WRAPPERS)
def test_core_wrappers_are_eager_attributes(wrapper_name):
    """Core wrappers are real module attributes, available without any lazy lookup."""
    assert wrapper_name in vars(model_wrappers)
