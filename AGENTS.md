<!--
# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense
-->

# AGENTS.md — PANAME

PANAME audits ML models for training-data leakage:
- membership inference attacks (MIAs),
- reconstruction attacks,
- attribute inference attacks (AIA) — *planned, no implementation yet*,

against wrapped target models on user-defined use cases.

Read this before changing code. Keep changes small, typed, and consistent with the interfaces below.
Human-facing process (issues, branches, reviews) lives in `CONTRIBUTING.md`; install details in `README.md`.

## Commands

Tooling is `uv` (0.13.4, Python 3.11 as in CI). **A hardware dependency group is mandatory**
because `torch` and `onnxruntime` ship hardware-specific wheels: exactly one of
`--group cpu`, `--group mac`, `--group cu126`, `--group cu130`.
Below, `$HW` stands for that group, e.g. `HW=cpu`.
If you don't know which one the user's machine needs, ask — don't guess `cu*`.

- Install (contributor): `uv sync --group $HW --dev --group docs`
- Optional extras, only when the task needs them (add to the `uv sync` line):
  - `--extra diffusion` — diffusion-model use cases and their tests
  - `--extra gguf-llm` — llama.cpp backend (GPU build needs `CMAKE_ARGS="-DGGML_CUDA=ON"`)
  - `--extra vllm-llm` — vLLM offline inference (**not available on macOS or CPU**)

Dev commands are [poethepoet](https://poethepoet.natn.io/) tasks defined in `[tool.poe.tasks]` of
`pyproject.toml` (the single source of truth — if a command changes, change it there).
`uv run poe` lists them; extra arguments are forwarded (e.g. `uv run poe test -k lira`).

- `uv run poe check` — **required before proposing any commit**: format, lint, type check, fast tests
- `uv run poe format` / `lint` / `typecheck` — individual steps of `check`
- `uv run poe test-unit` — unit tests only; network access is forbidden
- `uv run poe test-integration` — model/dataset integrations, including Hugging Face downloads
- `uv run poe test-functional` — attack × wrapper audits and use-case regressions, without CUDA or notebooks
- `uv run poe test-fast` — tests without Hugging Face downloads
- `uv run poe test` — most tests, fine on CPU (no notebook tests); run it when touching model wrappers,
  use cases, or anything Hugging Face–related
- `uv run poe test-all` — all tests, CUDA only; if you couldn't run it, say so in the MR rather than
  skipping silently
- `uv run poe hooks` — all pre-commit hooks, check-only (same as CI)
- `uv run poe docs` — Sphinx docs (needs `--group docs`)
- Run an audit:
  `uv run paname run-mia --use-case-name GPT2_WIKITEXT --mias Min-k-prob Z-lib Perplexity`

## Architecture: core interfaces

Before adding code, find the interface it belongs to. **Extend an existing interface rather than
creating a parallel one.**

| Concept | Interface | Path |
|---|---|---|
| Use case (model + data + dataloader bundle) | `PanameUseCase` | `src/paname/use_case.py` |
| Registered use cases | one module per use case | `use_cases/` (repo root) |
| Audit dataset (must have a `membership` column) | `MIADataset` | `src/paname/io/dataset.py` |
| Dataset → batches | `DataloaderBuilder` (Protocol) | `src/paname/io/dataset.py` |
| Model capabilities (loss, logits, logprobs, labels…) | `*ModelWrapper` Protocols | `src/paname/signal_extraction/model_wrappers/base.py` |
| Wrapper + batch → signal | `SignalExtractor` | `src/paname/signal_extraction/extractors.py` |
| Membership inference attack | `SignalBasedAbstractMIA` (preferred), `AbstractMIA` (legacy) | `src/paname/extraction_techniques/mia/base.py` |
| Shadow-model attacks (Shokri) | `AbstractShadowMIA` | `src/paname/extraction_techniques/mia/shadow_models/attacks/base.py` |
| Shadow-model likelihood attacks (LiRA, RMIA) | `AbstractLikelihoodRatioMIA` | `src/paname/extraction_techniques/mia/shadow_models/attacks/base.py` |
| Shadow model pool | `AbstractShadowModelPool`, `LocalModelShadowModelPool` | `src/paname/extraction_techniques/mia/shadow_models/pools/` |
| Reconstruction attack | `AbstractReconstruction` | `src/paname/extraction_techniques/reconstruction/base.py` |
| Data perturbation | `AbstractPerturbator` | `src/paname/perturbators/base.py` |
| Results + metrics export | `ExtractionTechniqueResults`, `MIAResult` | `src/paname/metrics/` |
| CLI (`paname run-mia`) registries | `MIA_REGISTRY`, `PANAME_USE_CASE_REGISTRY` | `src/paname/scripts/run_mia.py` |

Conventions to follow:
- Attacks declare what they need from the model through a wrapper **Protocol** type, not a concrete class.
- New MIAs subclass `SignalBasedAbstractMIA`, which separates signal extraction from scoring so users can cache signals:
  - `_acquire_signals(mia_dataset, dataloader_builder)` extracts raw signals over the whole dataset and returns a `NamedTuple`;
  - `compute_mia_score_from_signals(...)` is a pure `@staticmethod` taking those signals (testable without any model);
  - tuning knobs (e.g. `k` in Min-K%) are exposed through the `_parameters` property.
  
  Use `AbstractMIA` (per-batch `compute_batch_mia_score`) only when the attack cannot be decomposed this way.
- Reference-free attacks set `requires_fitting = False` and make `fit_mia` a no-op.
- Numerical constants (`EPSILON`, `DIV_EPSILON`) and paths come from `src/paname/config.py`.
- New MIAs and use cases must be registered in `src/paname/scripts/run_mia.py`.

### When an interface looks wrong
Do **not** silently work around it, fork it, or change its signature inside an unrelated task.
Instead: stop, describe the flaw (file, symbol, why it's a problem, proposed fix), and ask the user.
If they agree, the fix goes in a **dedicated MR**, separate from the feature work.

## Tests

- **Unit tests** — no use cases, no network, no model downloads. Use mocks, tiny dummy
  `MIADataset`s, fake wrappers implementing the Protocols, and the `*_from_signals` methods with
  hand-built arrays. Must run in seconds.
  - Shared MIA scoring checks live in `tests/unit/precomputed_mia/test_contract.py`; add a
    deterministic case in `cases.py` for each new signal-based attack and keep attack-specific
    mathematical and edge-case tests alongside it. Expected scores must be independent of
    the attack's implementation helpers.
  - The unit suite blocks network access. Use classifier/wrapper doubles for coordination tests
    and tiny local layers when testing tensor arithmetic.
- **Integration tests** — model/backend and dataset-loading checks in `tests/integration/`.
  Tests loading pretrained models or remote datasets belong here and retain the `huggingface`
  marker when applicable. These tests do not inherit functional-use-case fixtures.
- **Functional tests** — end-to-end on real use cases from `use_cases/` (small sizes).
  - `tests/functional/test_mia_matrix.py` collects the attack × wrapper Cartesian product;
    `mia_matrix.py` declares signal compatibility and `mia_use_cases.py` supplies small real
    backend variants. Incompatible pairs have explicit skip reasons; new attacks/wrappers
    require corresponding compatibility declarations. Keep selected AUC regressions separately.
  - Optional GGUF/vLLM backends skip when unavailable. vLLM also requires `--run-all` and CUDA.
    Real API cases require `PANAME_TEST_API_URL` and `PANAME_TEST_API_MODEL`, with optional
    `PANAME_TEST_API_KEY`; a configured backend failure must fail the test, not become a skip.
  - Any test that downloads from Hugging Face must be marked with `@pytest.mark.huggingface` (a
    `pytestmark = pytest.mark.huggingface` at module level when the whole file downloads) so that
    `-m "not huggingface"` keeps the fast suite offline. Report to the user if use-case relies on download from other location than huggingface. Fallback to a huggingface solution or explicitely ask the user if another marker is relevant.
  - Tests that need CUDA-only dependencies (e.g. vLLM) must be skipped unless `--run-all` is passed;
    reuse the existing `--run-all` mechanism in the test configuration, don't add a new one.
- Every new attack, wrapper or extractor ships with unit tests; every new use case with at least one
  functional smoke test.
- Test behaviour through public interfaces, not private helpers.

## Commits and merge requests

Full process in `CONTRIBUTING.md`. The rules you must always follow:
- Branch name: `<issue_number>-<summary>`, created from `origin/main`. Every MR is linked to an issue.
- Commit message: a short purpose line, a blank line, then a description; end with `Fix #<issue_number>`.
- Add the trailer `Assisted-by: <tool / model name>` to every commit you generated or substantially edited.
- Keep MRs that touch core interfaces small and scoped to that interface change.

## Don't

- Don't add dependencies without asking.
- Don't download large models or datasets in unit tests.
- Don't duplicate helpers across `use_cases/` or `examples/` — factor them into
  a shared helpers module in `use_cases/utils/` (e.g. `sklearn_helpers.py`, `huggingface_text_helpers.py`)
  or into `src/paname/utils/`.
- Don't bypass hooks with `--no-verify`.

<!-- How to handle knowledge / documentation ? Split what can be modified by AI and what should stay full human ? -->
