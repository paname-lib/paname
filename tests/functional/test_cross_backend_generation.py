# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Functional test for the cross-backend text-generation contract (FIX #21680).

Reuses the harness in :mod:`tests.functional.cross_backend` so the scenario matrix — greedy /
unconditional / over-long / sampled / decaying, plus the contract and batch-invariance FAIL
checks — is exercised as a blocking pipeline job and can never drift from the CLI example it
mirrors (``examples/others/compare_generation_backends.py``).

Every backend is attempted; one whose extra is not installed (or that needs a GPU this box lacks)
is skipped rather than failed. A contract failure — wrong batch layout, a missing ``finish_reasons``
row, or batch-variant greedy decoding — is a real bug and fails the test.

This test is heavy (it downloads and runs gpt2) and is gated behind the ``cross_backend`` pytest
mark so the ordinary CPU CI job ignores it; a dedicated CI job (with the gguf/vllm extras and a
GPU) is what makes it blocking.
"""

import pytest

from paname.signal_extraction.model_wrappers.base import FinishReasons
from tests.functional.cross_backend import (
    DEFAULT_GGUF_FILE,
    DEFAULT_GGUF_REPO,
    DEFAULT_HF_MODEL,
    DEFAULT_PROMPTS,
    build_scenarios,
    load_gguf,
    load_huggingface,
    load_vllm,
    run_scenario,
)


pytestmark = pytest.mark.cross_backend

#: Backends the functional test tries, in load order. Unavailable ones are skipped per-test.
BACKENDS = ("huggingface", "gguf", "vllm")

#: Small generation budget and context so the suite stays quick.
MAX_NEW_TOKENS = 16
SEED = 1234
CONTEXT_LENGTH = 512


def _load_backends() -> tuple[dict[str, object], dict[str, str]]:
    """Attempt every backend, recording (and skipping) the unavailable ones."""
    loaders = {
        "huggingface": lambda: load_huggingface(DEFAULT_HF_MODEL, CONTEXT_LENGTH, "cpu"),
        "gguf": lambda: load_gguf(DEFAULT_GGUF_REPO, DEFAULT_GGUF_FILE, CONTEXT_LENGTH, 4),
        "vllm": lambda: load_vllm(DEFAULT_HF_MODEL, CONTEXT_LENGTH),
    }

    wrappers: dict[str, object] = {}
    unavailable: dict[str, str] = {}
    for name in BACKENDS:
        try:
            wrappers[name] = loaders[name]()
        # Same skip-tolerances as the CLI example: a missing extra or an unrunnable backend reads
        # as "skipped, and here is why", not as a failure of the contract checks.
        except (ImportError, OSError, RuntimeError, TypeError) as exc:
            unavailable[name] = f"{type(exc).__name__}: {exc}"
    return wrappers, unavailable


@pytest.fixture(scope="session")
def wrappers_and_unavailable() -> tuple[dict[str, object], dict[str, str]]:
    """Load each backend once per session and reuse it across the parametrized tests."""
    return _load_backends()


def _skip_if_unavailable(backend: str, wrappers: dict[str, object], unavailable: dict[str, str]) -> object:
    if backend not in wrappers:
        pytest.skip(f"{backend} backend unavailable: {unavailable.get(backend)}")
    return wrappers[backend]


@pytest.mark.parametrize("backend", BACKENDS)
def test_no_contract_failures(backend, wrappers_and_unavailable):
    """None of the scenarios may violate the ``generate_text`` contract on any backend.

    The only acceptable outcome for an unsupported configuration is a ``NotImplementedError`` /
    ``ValueError`` refusal, which ``run_scenario`` turns into ``outcome.error`` and does *not*
    count as a failure. A shape, ``finish_reasons`` or batch-invariance violation is a bug.
    """
    wrappers, unavailable = wrappers_and_unavailable
    wrapper = _skip_if_unavailable(backend, wrappers, unavailable)

    failures: list[str] = []
    for scenario in build_scenarios(MAX_NEW_TOKENS, SEED):
        prompts = scenario.resolve_prompts(list(DEFAULT_PROMPTS))
        outcome = run_scenario(wrapper, scenario, prompts)
        for failure in outcome.failures:
            failures.append(f"[{scenario.name}] {failure}")

    assert failures == [], f"{backend} backend contract failures:\n" + "\n".join(failures)


@pytest.mark.parametrize("backend", BACKENDS)
def test_finish_reasons_aligned_per_row(backend, wrappers_and_unavailable):
    """Greedy conditional generation reports exactly one ``FinishReasons`` per generated row."""
    wrappers, unavailable = wrappers_and_unavailable
    wrapper = _skip_if_unavailable(backend, wrappers, unavailable)

    scenario = build_scenarios(MAX_NEW_TOKENS, SEED)[0]  # "greedy / conditional"
    prompts = scenario.resolve_prompts(list(DEFAULT_PROMPTS))
    outcome = run_scenario(wrapper, scenario, prompts)

    assert outcome.error == "", f"{backend} refused the greedy scenario: {outcome.error}"
    assert len(outcome.finish_reasons) == len(outcome.texts), f"{backend} finish_reasons mis-aligned"
    assert all(
        isinstance(reason, FinishReasons) for reason in outcome.finish_reasons
    ), f"{backend} leaked a non-FinishReasons value"
