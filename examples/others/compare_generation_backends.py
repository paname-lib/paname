# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Generate text from the same model through every available backend and compare the results.

Instruments the cross-backend consistency the text-generation work claims to deliver: the same
:class:`TextSamplingParameters` is pushed through the HuggingFace, GGUF and vLLM wrappers, and the
continuations are printed side by side.

The scenario matrix and the contract / batch-invariance / ``finish_reasons`` checks live in
:mod:`tests.functional.cross_backend`, the single harness shared with the functional test
(``tests/functional/test_cross_backend_generation.py``). This example is the human-in-the-loop
view of the same logic: it prints the output, while the functional test makes those same checks
blocking in CI.

The output has two kinds of line, and they carry very different weight.

**Contract checks are pass/fail.** ``generate_text`` promises ``batch_size`` batches, one
per input text, each holding ``num_samples`` continuations of that input, plus a
``finish_reasons`` list with one entry per row. That holds exactly, on every backend, regardless
of weights or quantisation. A FAIL here is a bug. The script also checks batch invariance under
greedy decoding: continuing a prompt alone and continuing it inside a batch must give the same
text, which is what catches left-padding and attention-mask mistakes.

**Text agreement is informational.** The GGUF file is a *quantised* copy of the HF checkpoint (Q8_0
by default), so the weights are not bit-identical and the two backends are not expected to agree
token for token, even greedily. What the comparison is good for is spotting *early* divergence:
continuations that split on the first token or two point at a configuration difference (a stray
penalty, a different truncation, a prompt that was cut differently), whereas a long shared prefix
that eventually drifts is just quantisation noise. To rule quantisation out entirely, point
``--gguf-file`` at an F32/F16 conversion of the same checkpoint.

Usage
-----
    uv run python examples/others/compare_generation_backends.py
    uv run python examples/others/compare_generation_backends.py --backends huggingface gguf
    uv run python examples/others/compare_generation_backends.py --max-new-tokens 40

Changing the model means changing it everywhere, or the comparison is meaningless::

    uv run python examples/others/compare_generation_backends.py \
        --hf-model distilgpt2 --gguf-repo QuantFactory/distilgpt2-GGUF --gguf-file distilgpt2.Q8_0.gguf

Backends whose extra is not installed are reported as unavailable and skipped, so this runs on a
CPU-only box with just the HF extra.
"""


# Make the shared harness importable when this example is run directly (its own directory is what
# ends up on sys.path, not the repo root, and the harness lives under `tests/functional/`).
import sys
from pathlib import Path


_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from collections.abc import Callable  # noqa: E402
from typing import Any  # noqa: E402

import tyro  # noqa: E402

from tests.functional.cross_backend import (  # noqa: E402
    DEFAULT_GGUF_FILE,
    DEFAULT_GGUF_REPO,
    DEFAULT_HF_MODEL,
    Scenario,
    build_scenarios,
    load_gguf,
    load_huggingface,
    load_vllm,
    report_agreement,
    report_preflight,
    run_scenario,
    warn_on_model_mismatch,
)


def main(
    hf_model: str = DEFAULT_HF_MODEL,
    gguf_repo: str = DEFAULT_GGUF_REPO,
    gguf_file: str = DEFAULT_GGUF_FILE,
    backends: tuple[str, ...] = ("huggingface", "gguf", "vllm"),
    prompts: tuple[str, ...] = ("The capital of France is", "The mitochondrion is an organelle that"),
    max_new_tokens: int = 30,
    context_length: int = 1024,
    seed: int = 1234,
    device: str = "cpu",
    n_threads: int = 4,
) -> None:
    """Generate from the same model on every requested backend and print the comparison.

    Parameters
    ----------
    hf_model : str
        HF checkpoint, used by the HuggingFace and vLLM backends.
    gguf_repo, gguf_file : str
        Hub repo and filename of the GGUF conversion of that same checkpoint. Change these together
        with ``hf_model`` or the text comparison is meaningless.
    backends : tuple[str, ...]
        Which backends to attempt. Unavailable ones are reported and skipped.
    prompts : tuple[str, ...]
        Prefixes to continue in the conditional scenarios. Pick unrelated ones: a row landing
        against the wrong prefix is then obvious by eye.
    max_new_tokens : int
        Continuation length.
    context_length : int
        Context window given to every backend, so truncation behaves comparably.
    seed : int
        Sampler seed for the seeded scenarios.
    device : str
        Torch device for the HuggingFace backend.
    n_threads : int
        CPU threads for llama.cpp.
    """
    import logging

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

    loaders: dict[str, Callable[[], Any]] = {
        "huggingface": lambda: load_huggingface(hf_model, context_length, device),
        "gguf": lambda: load_gguf(gguf_repo, gguf_file, context_length, n_threads),
        "vllm": lambda: load_vllm(hf_model, context_length),
    }

    for name in backends:
        if name not in loaders:
            raise ValueError(f"Unknown backend {name!r}; pick from {sorted(loaders)}.")

    wrappers: dict[str, Any] = {}
    unavailable: dict[str, str] = {}
    for name in backends:
        print(f"loading {name} ...")
        try:
            wrappers[name] = loaders[name]()
        # TypeError is in here on purpose: a constructor signature drifting out from under this
        # script should read as "skipped, and here is why", not as a traceback halfway through.
        except (ImportError, OSError, RuntimeError, TypeError) as exc:
            unavailable[name] = f"{type(exc).__name__}: {exc}"
            print(f"  unavailable, skipping — {type(exc).__name__}: {exc}")

    if not wrappers:
        print("\nNo backend could be loaded.")
        return

    print(f"\nmodel:  {hf_model}")
    print(f"gguf:   {gguf_repo}/{gguf_file}")
    print(f"loaded: {', '.join(sorted(wrappers))}")
    if unavailable:
        print(f"skipped: {', '.join(sorted(unavailable))}")

    warn_on_model_mismatch(hf_model, gguf_repo, wrappers)
    print(
        "\nNOTE: FAIL lines are contract violations and are bugs. Text agreement is informational:\n"
        "the GGUF weights are quantised, so exact agreement with HuggingFace is not expected.\n"
        "Early divergence signals a configuration difference; late divergence is quantisation noise."
    )

    scenarios: list[Scenario] = build_scenarios(max_new_tokens, seed)
    report_preflight(wrappers, scenarios)

    total_failures = 0
    for scenario in scenarios:
        scenario_prompts = scenario.resolve_prompts(list(prompts))

        print(f"\n{'=' * 100}\n{scenario.name}")
        if scenario.note:
            print(f"  ({scenario.note})")
        if not scenario.conditional:
            print("  prompts: none — generating from the BOS seed")
        else:
            shown = [prompt if len(prompt) <= 70 else f"...{prompt[-67:]}" for prompt in scenario_prompts]
            print(f"  prompts: {shown}")

        results: dict[str, Any] = {}
        for name, wrapper in wrappers.items():
            results[name] = run_scenario(wrapper, scenario, scenario_prompts)

        for name in sorted(results):
            outcome = results[name]
            print(f"\n  {name}:")

            if outcome.error:
                print(f"    refused — {outcome.error}")
            for failure in outcome.failures:
                total_failures += 1
                print(f"    FAIL — {failure}")
            for label, text in zip(outcome.labels, outcome.texts):
                print(f"    [{label}] {text!r}")

        if scenario.compare_text:
            agreement = report_agreement(results)
            if agreement:
                print("\n  agreement:")
                print("\n".join(agreement))
        else:
            print("\n  agreement: not compared (nondeterministic or backend-specific)")

    print(f"\n{'=' * 100}")
    if total_failures:
        print(f"{total_failures} contract failure(s) — see FAIL lines above.")
    else:
        print("No contract failures. Remaining differences are weights and sampling, not layout.")

    for wrapper in wrappers.values():
        close = getattr(wrapper, "close", None)
        if callable(close):
            close()


if __name__ == "__main__":
    tyro.cli(main)
