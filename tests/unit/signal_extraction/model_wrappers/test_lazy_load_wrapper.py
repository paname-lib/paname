# SPDX-FileCopyrightText: 2026 PANAME Consortium (ANSSI, CNIL, Inria and PEReN)
#
# SPDX-License-Identifier: MIT

"""Unit tests for the ``eval()`` lifecycle of model wrappers.

Covers the refcounting load/unload semantics of :class:`LazyLoadModelWrapper`
(model materialized once and released once the reference count returns to zero),
and the pre/post evaluation hooks of :class:`ModelWrapperBase`.
"""

import pytest

from paname.signal_extraction.model_wrappers.base import LazyLoadModelWrapper, ModelWrapperBase


class _MemoryModel(ModelWrapperBase):
    """Minimal concrete wrapper materialized by the lazy loader."""


class _CountingLazyWrapper(LazyLoadModelWrapper[object, _MemoryModel]):
    """A lazy loader that counts how many times it loads the raw model."""

    def __init__(self) -> None:
        self.load_calls = 0
        super().__init__(self._load, lambda _local: _MemoryModel())

    def _load(self) -> object:
        self.load_calls += 1
        return object()


def test_lazy_load_model_is_loaded_once_across_nested_eval_blocks() -> None:
    lazy = _CountingLazyWrapper()
    with lazy.eval() as outer:
        assert lazy.load_calls == 1
        with lazy.eval() as inner:
            # Nested entry must reuse the cached materialized model, not reload.
            assert inner is outer
            assert lazy.load_calls == 1
    assert lazy.load_calls == 1


def test_lazy_load_model_is_unloaded_when_outermost_eval_exits() -> None:
    lazy = _CountingLazyWrapper()
    with lazy.eval(), lazy.eval():
        pass
    # Both `with` blocks have exited, so the reference count is back to zero and
    # the cached model is released: the next ``eval()`` must reload from scratch.
    with lazy.eval():
        assert lazy.load_calls == 2


def test_lazy_load_inner_exit_does_not_unload_while_outer_is_open() -> None:
    lazy = _CountingLazyWrapper()
    with lazy.eval():
        with lazy.eval():
            pass
        # The inner `with` is gone but the outer one still holds a reference, so
        # the model must remain materialized and a new nested block must not reload.
        with lazy.eval():
            assert lazy.load_calls == 1
    # Once the outer block exits, the model is finally released.
    with lazy.eval():
        assert lazy.load_calls == 2


def test_model_wrapper_base_runs_pre_and_post_evaluation_around_body() -> None:
    events: list[str] = []
    materialized = _MemoryModel()

    class _HookWrapper(ModelWrapperBase):
        def pre_evaluation(self):  # type: ignore[override]
            events.append("pre")
            return materialized

        def post_evaluation(self, model_wrapper):  # type: ignore[override]
            events.append(f"post:{model_wrapper is materialized}")

    with _HookWrapper().eval() as model:
        # ``eval()`` yields whatever ``pre_evaluation()`` returned.
        assert model is materialized
        assert events == ["pre"]
    assert events == ["pre", "post:True"]


def test_model_wrapper_base_post_evaluation_runs_even_on_error() -> None:
    events: list[str] = []

    class _HookWrapper(ModelWrapperBase):
        def pre_evaluation(self):  # type: ignore[override]
            events.append("pre")
            return self

        def post_evaluation(self, model_wrapper):  # type: ignore[override]
            events.append("post")

    with pytest.raises(RuntimeError), _HookWrapper().eval():
        raise RuntimeError("boom")
    assert events == ["pre", "post"]
