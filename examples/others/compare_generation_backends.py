# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Generate text from the same model through every available backend and compare the results.

Instruments the cross-backend consistency the text-generation work claims to deliver: the same
:class:`TextSamplingParameters` is pushed through the HuggingFace, GGUF and vLLM wrappers, and the
continuations are printed side by side.

The output has two kinds of line, and they carry very different weight.

**Contract checks are pass/fail.** ``generate_text`` promises ``num_samples`` batches, each the same
length as ``batch["text"]``, with row ``i`` of every batch a continuation of input ``i``. That holds
exactly, on every backend, regardless of weights or quantisation. A FAIL here is a bug. The script
also checks batch invariance under greedy decoding: continuing a prompt alone and continuing it
inside a batch must give the same text, which is what catches left-padding and attention-mask
mistakes.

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

import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import tyro

from paname.signal_extraction.model_wrappers.base import TextSamplingParameters


logger = logging.getLogger("paname")

DEFAULT_HF_MODEL = "openai-community/gpt2"
DEFAULT_GGUF_REPO = "QuantFactory/gpt2-GGUF"
DEFAULT_GGUF_FILE = "gpt2.Q8_0.gguf"

#: Deliberately unrelated, so a row that lands against the wrong prefix is obvious by eye.
DEFAULT_PROMPTS = [
    "The capital of France is",
    "The mitochondrion is an organelle that",
]

#: Padding used to overflow the context window and force left-truncation.
_OVERLONG_FILLER = "word " * 2000


## ---------------------------------------------------------
##                      Scenarios
## ---------------------------------------------------------


@dataclass(frozen=True)
class Scenario:
    """One generation configuration, run identically against every backend."""

    name: str
    sampling_parameters: TextSamplingParameters
    conditional: bool = True
    note: str = ""
    #: Overrides the CLI prompts. None means "use whatever was passed on the command line".
    prompts: tuple[str, ...] | None = None
    #: Cross-backend text agreement only means something under greedy decoding.
    compare_text: bool = True
    #: Re-run each prompt alone and check the batched result matches. Greedy only.
    check_batch_invariance: bool = False

    def resolve_prompts(self, cli_prompts: list[str]) -> list[str]:
        """Prompts this scenario actually runs on."""
        return list(self.prompts) if self.prompts is not None else cli_prompts


def build_scenarios(max_new_tokens: int, seed: int) -> list[Scenario]:
    """The comparison matrix.

    Greedy is the only configuration where backends *should* line up, so it carries the weight of
    the text comparison. The sampled and decaying cases are there to show that each backend is
    self-consistent and to surface the options a backend refuses outright.
    """
    greedy = TextSamplingParameters(num_samples=1, max_new_tokens=max_new_tokens, initial_temp=0, final_temp=0)

    return [
        Scenario(
            name="greedy / conditional",
            sampling_parameters=greedy,
            note="the load-bearing comparison: deterministic everywhere",
            check_batch_invariance=True,
        ),
        Scenario(
            name="greedy / unconditional",
            sampling_parameters=greedy,
            conditional=False,
            note="exercises each backend's BOS-seed fallback",
        ),
        Scenario(
            name="greedy / over-long prompt",
            sampling_parameters=greedy,
            prompts=(_OVERLONG_FILLER + "The capital of France is",),
            note="forces left-truncation; a backend truncating right continues from filler",
        ),
        Scenario(
            name="fixed temperature (decay control)",
            sampling_parameters=TextSamplingParameters(
                num_samples=1, max_new_tokens=max_new_tokens, initial_temp=1.0, top_k=40, seed=seed
            ),
            note="the decaying scenario's endpoint held constant — runs everywhere",
            compare_text=False,
        ),
        Scenario(
            name="sampled, seeded",
            sampling_parameters=TextSamplingParameters(
                num_samples=2, max_new_tokens=max_new_tokens, initial_temp=1.0, top_k=40, seed=seed
            ),
            note="reproducible within a backend, not across (different RNGs)",
            compare_text=False,
        ),
        Scenario(
            name="decaying temperature",
            sampling_parameters=TextSamplingParameters(
                num_samples=1, max_new_tokens=max_new_tokens, initial_temp=2.0, final_temp=1.0, top_k=40, seed=seed
            ),
            note="vLLM refuses this by design; that refusal IS the result",
            compare_text=False,
        ),
    ]


## ---------------------------------------------------------
##                      Backend loading
## ---------------------------------------------------------


def load_huggingface(hf_model: str, context_length: int, device: str) -> Any:
    """Load the HF causal-LM wrapper."""
    from transformers import AutoModelForCausalLM, AutoTokenizer  # pylint: disable=import-outside-toplevel

    from paname.signal_extraction.model_wrappers.huggingface_lm import (  # pylint: disable=import-outside-toplevel
        HuggingfaceCausalLMWrapper,
    )

    tokenizer = AutoTokenizer.from_pretrained(hf_model)
    # generate_text reads the truncation budget off the tokenizer, not off the wrapper, so this is
    # the knob that actually makes HF truncate like the other two.
    tokenizer.model_max_length = context_length

    return HuggingfaceCausalLMWrapper(
        model=AutoModelForCausalLM.from_pretrained(hf_model),
        tokenizer=tokenizer,
        max_length=context_length,
        device=device,
    )


def load_gguf(gguf_repo: str, gguf_file: str, context_length: int, n_threads: int) -> Any:
    """Download and load the GGUF wrapper. Requires the ``gguf-llm`` extra."""
    from huggingface_hub import hf_hub_download  # pylint: disable=import-outside-toplevel

    from paname.signal_extraction.model_wrappers.gguf_lm import (  # pylint: disable=import-outside-toplevel
        GGUFModelWrapper,
    )

    return GGUFModelWrapper(
        model_path=hf_hub_download(repo_id=gguf_repo, filename=gguf_file),
        n_ctx=context_length,
        n_batch=512,
        n_threads=n_threads,
    )


def load_vllm(hf_model: str, context_length: int) -> Any:
    """Load the vLLM wrapper on the same HF checkpoint. Requires the ``vllm-llm`` extra and a GPU."""
    from paname.signal_extraction.model_wrappers.vllm_offline_lm import (  # pylint: disable=import-outside-toplevel
        VllmModelWrapper,
    )

    return VllmModelWrapper(model_path=hf_model, model_max_length=context_length)


## ---------------------------------------------------------
##                      Running a scenario
## ---------------------------------------------------------


@dataclass
class Outcome:
    """What a backend did with a scenario.

    ``texts`` holds the raw continuations and is what gets compared; ``labels`` is display only.
    Keeping them apart matters: comparing the formatted lines would give every pair a shared prefix
    the length of the label.
    """

    texts: list[str] = field(default_factory=list)
    labels: list[str] = field(default_factory=list)
    #: Why the backend produced nothing (refusal, or a broken contract).
    error: str = ""
    #: Contract failures, printed as FAIL lines. Non-empty means a bug, not a difference.
    failures: list[str] = field(default_factory=list)


def check_shape(generated_batches: Any, scenario: Scenario, prompt_count: int) -> list[str]:
    """Check the documented return layout: ``num_samples`` batches of ``prompt_count`` rows each."""
    failures = []
    expected_batches = scenario.sampling_parameters.num_samples
    expected_rows = prompt_count if scenario.conditional else 1

    if not isinstance(generated_batches, list):
        return [f"expected a list of batches, got {type(generated_batches).__name__}"]
    if len(generated_batches) != expected_batches:
        failures.append(f"expected {expected_batches} batches, got {len(generated_batches)}")

    for index, generated_batch in enumerate(generated_batches):
        if "text" not in generated_batch:
            failures.append(f"batch {index} has no 'text' key")
            continue
        rows = len(generated_batch["text"])
        if rows != expected_rows:
            failures.append(f"batch {index} has {rows} rows, expected {expected_rows}")

    return failures


def check_batch_invariance(wrapper: Any, scenario: Scenario, prompts: list[str], batched: list[str]) -> list[str]:
    """Greedy decoding must not depend on what else was in the batch.

    Re-runs each prompt on its own and compares. A mismatch means the batched path is feeding the
    model something different — right-padding, a missing attention mask, or a prompt truncated
    against the wrong end.
    """
    if len(prompts) < 2 or len(batched) != len(prompts):
        return []

    failures = []
    for index, prompt in enumerate(prompts):
        try:
            alone = wrapper.generate_text(batch={"text": [prompt]}, sampling_parameters=scenario.sampling_parameters)
        except (NotImplementedError, ValueError) as exc:
            return [f"could not re-run prompt {index} alone: {type(exc).__name__}: {exc}"]

        solo_text = alone[0]["text"][0]
        if solo_text != batched[index]:
            shared = common_prefix_length(solo_text, batched[index])
            failures.append(
                f"prompt {index} differs alone vs batched (shared prefix {shared} chars); "
                f"alone={solo_text[:60]!r} batched={batched[index][:60]!r}"
            )

    return failures


def run_scenario(wrapper: Any, scenario: Scenario, prompts: list[str]) -> Outcome:
    """Run one scenario against one backend, turning a refusal into a reportable outcome.

    ``NotImplementedError`` is an intentional backend limitation and ``ValueError`` a rejected
    configuration; neither should abort the sweep, since knowing *which* backend refused is the
    point of the exercise.
    """
    batch = {"text": prompts} if scenario.conditional else None

    try:
        generated_batches = wrapper.generate_text(batch=batch, sampling_parameters=scenario.sampling_parameters)
    except (NotImplementedError, ValueError) as exc:
        return Outcome(error=f"{type(exc).__name__}: {exc}")

    prompt_count = len(prompts)
    failures = check_shape(generated_batches, scenario, prompt_count)
    if failures:
        return Outcome(error="contract violated, output not comparable", failures=failures)

    outcome = Outcome()
    for sample_index, generated_batch in enumerate(generated_batches):
        for row_index, text in enumerate(generated_batch["text"]):
            outcome.texts.append(text)
            outcome.labels.append(f"prompt {row_index}, sample {sample_index}")

    if scenario.check_batch_invariance and scenario.conditional:
        outcome.failures.extend(check_batch_invariance(wrapper, scenario, prompts, outcome.texts))

    return outcome


## ---------------------------------------------------------
##                      Reporting
## ---------------------------------------------------------


def common_prefix_length(left: str, right: str) -> int:
    """Number of leading characters two continuations share."""
    limit = min(len(left), len(right))
    for index in range(limit):
        if left[index] != right[index]:
            return index
    return limit


def report_agreement(results: dict[str, Outcome]) -> list[str]:
    """Pairwise shared-prefix summary for the backends that produced output."""
    produced = {name: outcome for name, outcome in results.items() if outcome.texts}
    if len(produced) < 2:
        return []

    lines = []
    names = sorted(produced)
    for position, left_name in enumerate(names):
        for right_name in names[position + 1 :]:
            left, right = produced[left_name].texts, produced[right_name].texts
            if len(left) != len(right):
                lines.append(f"    {left_name} vs {right_name}: different output shapes, not comparable")
                continue

            identical = 0
            shared = []
            for left_text, right_text in zip(left, right):
                shared.append(common_prefix_length(left_text, right_text))
                if left_text == right_text:
                    identical += 1

            lines.append(
                f"    {left_name} vs {right_name}: {identical}/{len(left)} identical, "
                f"shared prefix {min(shared)}-{max(shared)} chars"
            )
    return lines


def report_preflight(wrappers: dict[str, Any], scenarios: list[Scenario]) -> None:
    """Print which backends refuse which scenarios, before any generation runs.

    This is what ``check_sampling_parameters`` is for: the answer is knowable from the config alone,
    so there is no reason to find out several scenarios into the sweep.
    """
    print(f"\n{'=' * 100}\npre-flight (check_sampling_parameters)")
    for scenario in scenarios:
        refusals = []
        for name, wrapper in sorted(wrappers.items()):
            try:
                wrapper.check_sampling_parameters(scenario.sampling_parameters)
            except NotImplementedError as exc:
                refusals.append(f"{name} ({exc})")
        status = "; ".join(refusals) if refusals else "all backends accept"
        print(f"  {scenario.name}: {status}")


def warn_on_model_mismatch(hf_model: str, gguf_repo: str, loaded: dict[str, Any]) -> None:
    """Cross-backend comparison is meaningless if the checkpoints differ."""
    if "gguf" not in loaded or len(loaded) < 2:
        return

    hf_stem = hf_model.rsplit("/", maxsplit=1)[-1].lower()
    if hf_stem not in gguf_repo.lower():
        print(
            f"\nWARNING: --hf-model ({hf_model}) and --gguf-repo ({gguf_repo}) look like different\n"
            "checkpoints. Text agreement below will be meaningless; contract checks still hold."
        )


## ---------------------------------------------------------
##                      Entry point
## ---------------------------------------------------------


def main(
    hf_model: str = DEFAULT_HF_MODEL,
    gguf_repo: str = DEFAULT_GGUF_REPO,
    gguf_file: str = DEFAULT_GGUF_FILE,
    backends: tuple[str, ...] = ("huggingface", "gguf", "vllm"),
    prompts: tuple[str, ...] = tuple(DEFAULT_PROMPTS),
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

    scenarios = build_scenarios(max_new_tokens, seed)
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

        results: dict[str, Outcome] = {}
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
