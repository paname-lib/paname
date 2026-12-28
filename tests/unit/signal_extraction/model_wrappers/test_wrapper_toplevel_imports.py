# SPDX-FileCopyrightText: 2026 PANAME Consortium (ANSSI, CNIL, Inria and PEReN)
#
# SPDX-License-Identifier: MIT

"""Unit tests for the ``model_wrappers`` package re-export surface.

Focus on the public contract of ``__init__.py``: a single import point for every
wrapper, with optional-dependency wrappers resolved lazily so that importing the
package never fails when an extra is missing.
"""

from __future__ import annotations

from paname.signal_extraction import model_wrappers


def test_all_core_wrappers_are_directly_importable() -> None:
    """Wrappers on core dependencies must be available eagerly."""
    for name in [
        "HuggingfaceCausalLMWrapper",
        "HuggingfaceMaskedLMWrapper",
        "HuggingfaceTokenClassificationWrapper",
        "OpenAICompatibleLLMWrapper",
        "SklearnClassifierWrapper",
        "SklearnRegressorWrapper",
        "TorchClassifierWrapper",
    ]:
        assert hasattr(model_wrappers, name), name


def test_lazy_wrappers_are_in_all_and_dir() -> None:
    """Optional wrappers are advertised in ``__all__`` and ``dir()`` even when
    the matching extra is not installed."""
    for name in ["DiffusersTextToImageWrapper", "GGUFModelWrapper", "ONNXWrapper", "VllmModelWrapper"]:
        assert name in model_wrappers.__all__
        assert name in dir(model_wrappers)
        target = model_wrappers._OPTIONAL_WRAPPERS[name]
        assert isinstance(target, str) and target


def test_lazy_wrapper_access_resolves_or_raises_import_error() -> None:
    """Accessing a lazy wrapper either resolves it or raises the module's own
    ``ImportError`` -- never a plain ``AttributeError``."""
    for name in model_wrappers._OPTIONAL_WRAPPERS:
        try:
            wrapper = getattr(model_wrappers, name)
        except ImportError:
            # Extra not installed: the package stays importable and forwards
            # the module's friendly extra-specific ImportError. All good.
            continue
        assert wrapper is not None


def test_unknown_attribute_raises_attribute_error() -> None:
    """Names outside ``__all__`` / the lazy map must not resolve."""
    unknown_name = "ThisWrapperDoesNotExist"
    try:
        getattr(model_wrappers, unknown_name)
    except AttributeError:
        pass
    else:  # pragma: no cover - fails loudly if resolution logic regresses
        raise AssertionError("expected AttributeError for unknown name")


def test_all_resolvable_wrappers_expose_eval() -> None:
    """Every concrete wrapper published by the package exposes an ``eval()`` method.

    ``eval()`` is a core part of the model-wrapper contract: extraction techniques
    wrap their signal calls in ``with wrapper.eval() as model:``. It must therefore
    exist on every wrapper class, whether backed by a core or an optional extra.
    """
    for name in model_wrappers.__all__:
        try:
            wrapper = getattr(model_wrappers, name)
        except ImportError:
            continue  # optional wrapper whose extra is not installed
        assert isinstance(wrapper, type), name
        assert hasattr(wrapper, "eval") and callable(wrapper.eval), name


def test_all_exports_are_resolvable() -> None:
    """Every public name degrades gracefully: present or specifically ImportError."""
    for name in model_wrappers.__all__:
        try:
            obj = getattr(model_wrappers, name)
        except ImportError:
            assert name in model_wrappers._OPTIONAL_WRAPPERS
        else:
            assert obj is not None
