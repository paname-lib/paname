<!--
# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense
-->

# AGENTS.md — PANAME

PANAME audits ML models for training-data leakage: membership inference attacks (MIAs) and
reconstruction attacks, run against wrapped target models on user-defined use cases.

Read this before changing code. Keep changes small, typed, and consistent with the interfaces below.
Human-facing process (issues, branches, reviews) lives in `CONTRIBUTING.md`; install details in `README.md`.

## Commands

Tooling is `uv` (0.9.11, Python 3.11 as in CI). **A hardware dependency group is mandatory**
because `torch` and `onnxruntime` ship hardware-specific wheels: exactly one of
`--group cpu`, `--group mac`, `--group cu126`, `--group cu130`.
Below, `$HW` stands for that group, e.g. `HW=cpu`.
If you don't know which one the user's machine needs, ask — don't guess `cu*`.

- Install (contributor): `uv sync --group $HW --dev --group reporting --group docs`
- Optional extras, only when the task needs them (add to the `uv sync` line):
  - `--extra diffusion` — diffusion-model use cases and their tests
  - `--extra gguf-llm` — llama.cpp backend (GPU build needs `CMAKE_ARGS="-DGGML_CUDA=ON"`)
  - `--extra vllm-llm` — vLLM offline inference (**not available on macOS or CPU**)
- Format: `uv run ruff format .`
- Lint: `uv run ruff check . --fix`
- Type check: `uv run pyright .`
- All pre-commit hooks (same checks as CI, check-only): `uv run pre-commit run --all-files`
- Fast tests (no Hugging Face downloads): `uv run pytest -k "not huggingface"`
- Default tests (most tests, fine on CPU, no notebook tests): `uv run pytest`
- Full tests (CUDA machines only): `uv run pytest --run-all`
- Run an audit (needs `--group reporting`):
  `uv run paname run-mia --use-case-name GPT2_WIKITEXT --mias Min-k-prob Z-lib Perplexity`
- Docs (needs `--group docs`): `cd docs && uv run make html`

Before proposing any commit: format, lint, pyright and the fast tests must pass.
Run the default suite when touching model wrappers, use cases, or anything Hugging Face–related.
`--run-all` only works with CUDA; if you couldn't run it, say so in the MR rather than skipping silently.

## Architecture: core interfaces

Before adding code, find the interface it belongs to. **Extend an existing interface rather than
creating a parallel one.**

| Concept | Interface | Path |
|---|---|---|
| Use case (model + data + dataloader bundle) | `PanameUseCase` | `src/paname/use_case.py` |
| Registered use cases | one module per use case | `src/paname/use_cases/` |
| Audit dataset (must have a `membership` column) | `MIADataset` | `src/paname/io/dataset.py` |
| Dataset → batches | `DataloaderBuilder` (Protocol) | `src/paname/io/dataset.py` |
| Model capabilities (loss, logits, logprobs, labels…) | `*ModelWrapper` Protocols | `src/paname/signal_extraction/model_wrappers/base.py` |
| Wrapper + batch → signal | `SignalExtractor` | `src/paname/signal_extraction/extractors.py` |
| Membership inference attack | `AbstractMIA` | `src/paname/extraction_techniques/mia/base.py` |
| Shadow-model attacks (LiRA, RMIA, Shokri) | `AbstractShadowMIA`, `AbstractONOFFShadowMIA` | `src/paname/extraction_techniques/mia/abstract_*.py` |
| Shadow model pool | `AbstractShadowModelPool`, `LocalModelShadowModelPool` | `src/paname/extraction_techniques/mia/shadow_models/` |
| Reconstruction attack | `AbstractReconstruction` | `src/paname/extraction_techniques/reconstruction/base.py` |
| Data perturbation | `PerturbationEstimator` | `src/paname/perturbator/base.py` |
| Results + metrics export | `ExtractionTechniqueResults`, `MIAResult` | `src/paname/metrics/` |
| CLI (`paname run-mia`) registries | `MIA_REGISTRY`, `PANAME_USE_CASE_REGISTRY` | `src/paname/scripts/run_mia.py` |

Conventions to follow:
- Attacks declare what they need from the model through a wrapper **Protocol** type, not a concrete class.
- If a MIA can rely only on intermediate signals, it should expose a pure `compute_mia_score_from_signals(...)`
  (testable without any model) and a `compute_batch_mia_score(batch)` that extracts signals then delegates to it.
  This lets users cache signals.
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
- **Functional tests** — end-to-end on real use cases from `src/paname/use_cases/` (small sizes).
  - Any test that downloads from Hugging Face must have `huggingface` in its name/node id so that
    `-k "not huggingface"` keeps the fast suite offline.
  - Tests that need CUDA-only dependencies (e.g. vLLM) must be skipped unless `--run-all` is passed;
    reuse the existing `--run-all` mechanism in the test configuration, don't add a new one.
- Every new attack, wrapper or extractor ships with unit tests; every new use case with at least one
  functional smoke test.
- Test behaviour through public interfaces, not private helpers.

## Commits and merge requests

See @CONTRIBUTING.md for details


## Don't

- Don't add dependencies without asking.
- Don't download large models or datasets in unit tests.
- Don't duplicate helpers across `src/paname/use_cases/` or `examples/` — factor them into
  a shared helpers module in `src/paname/use_cases/` or into `src/paname/utils/`.
- Don't bypass hooks with `--no-verify`.

<!-- How to handle knowledge / documentation ? Split what can be modified by AI and what should stay full human ? -->
