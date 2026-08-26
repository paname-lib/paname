# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Shared cross-backend text-generation harness.

This module is the single source of truth for the scenario matrix, the contract/batch-invariance
checks and the backend loaders that both the CLI example
(``examples/others/compare_generation_backends.py``) and the functional test
(``tests/functional/test_cross_backend_generation.py``) reuse.

Having them share the harness (rather than each maintaining its own copy) is what lets the scenario
matrix be promoted into a blocking pipeline job without drifting: the example keeps its role as a
human-in-the-loop comparison, the functional test fails on any contract violation, and both run the
exact same checks.

This module intentionally imports nothing heavy at module level. The backends (Transformers,
llama.cpp, vLLM) are imported lazily inside their loaders so that importing the harness — and
running the pure-logic checks — works even on a box that only has the HuggingFace extra.
"""

from dataclasses import dataclass, field
from typing import Any

from paname.signal_extraction.model_wrappers.base import FinishReasons, TextSamplingParameters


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
    #: One :class:`FinishReasons` per generated row, aligned with ``texts``.
    finish_reasons: list[FinishReasons] = field(default_factory=list)
    #: Why the backend produced nothing (refusal, or a broken contract).
    error: str = ""
    #: Contract failures, printed as FAIL lines. Non-empty means a bug, not a difference.
    failures: list[str] = field(default_factory=list)


def check_shape(generated_batches: Any, scenario: Scenario, prompt_count: int) -> list[str]:
    """Check the documented return layout: ``prompt_count`` batches (one per input) of ``num_samples`` rows each."""
    failures = []
    expected_batches = prompt_count if scenario.conditional else 1
    expected_rows = scenario.sampling_parameters.num_samples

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


def check_finish_reasons(finish_reasons: Any, scenario: Scenario, prompt_count: int) -> list[str]:
    """Check the documented ``finish_reasons`` layout: one reason per generated row.

    ``finish_reasons[i * num_samples + s]`` corresponds to
    ``generated_batches[i]["text"][s]``, so the total is
    ``(prompt_count if conditional else 1) * num_samples``.
    """
    failures = []
    total_rows = (prompt_count if scenario.conditional else 1) * scenario.sampling_parameters.num_samples

    if not isinstance(finish_reasons, list):
        return [f"expected a list of finish reasons, got {type(finish_reasons).__name__}"]
    if len(finish_reasons) != total_rows:
        failures.append(f"expected {total_rows} finish reasons, got {len(finish_reasons)}")
        return failures

    for index, reason in enumerate(finish_reasons):
        if not isinstance(reason, FinishReasons):
            failures.append(f"finish reason {index} is {type(reason).__name__}, expected FinishReasons")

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
            alone, _ = wrapper.generate_text(batch={"text": [prompt]}, sampling_parameters=scenario.sampling_parameters)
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
        generated_batches, finish_reasons = wrapper.generate_text(
            batch=batch, sampling_parameters=scenario.sampling_parameters
        )
    except (NotImplementedError, ValueError) as exc:
        return Outcome(error=f"{type(exc).__name__}: {exc}")

    prompt_count = len(prompts)
    failures = check_shape(generated_batches, scenario, prompt_count)
    failures += check_finish_reasons(finish_reasons, scenario, prompt_count)
    if failures:
        return Outcome(error="contract violated, output not comparable", failures=failures)

    outcome = Outcome(finish_reasons=list(finish_reasons))
    for input_index, generated_batch in enumerate(generated_batches):
        for sample_index, text in enumerate(generated_batch["text"]):
            outcome.texts.append(text)
            outcome.labels.append(f"prompt {input_index}, sample {sample_index}")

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
