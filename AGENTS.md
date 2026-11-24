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

Tooling is `uv` (0.13.4, Python 3.11 as in CI).
Core dependencies (`torch`, `torchvision`) are in base project dependencies.

- Install (contributor): `uv sync --dev --group docs`
- Optional extras, only when the task needs them (add to the `uv sync` line):
  - `--extra onnx-cpu` — ONNX model wrapper and use case (CPU)
  - `--extra onnx-gpu` — ONNX model wrapper and use case with GPU runtime (**not available on macOS**)
  - `--extra diffusion` — diffusion-model use cases and their tests
  - `--extra gguf-llm` — llama.cpp backend (GPU build needs `CMAKE_ARGS="-DGGML_CUDA=ON"`)
  - `--extra vllm-llm` — vLLM offline inference (**not directly available on macOS or CPU**)

Dev commands are [poethepoet](https://poethepoet.natn.io/) tasks defined in `[tool.poe.tasks]` of
`pyproject.toml` (the single source of truth — if a command changes, change it there).
`uv run poe` lists them; extra arguments are forwarded (e.g. `uv run poe test -k lira`).

- `uv run poe check` — **required before proposing any commit**: format, lint, type check, fast tests
- `uv run poe format` / `lint` / `typecheck` — individual steps of `check`
- `uv run poe test-fast` — tests without Hugging Face downloads
- `uv run poe test-all` — all tests; if you couldn't run it, say so in the MR rather than
  skipping silently
- `uv run poe hooks` — all pre-commit hooks, check-only (same as CI)
- `uv run poe docs` — Sphinx docs (needs `--group docs`)
- Run an audit:
  `uv run paname mia run --use-case-name GPT2_WIKITEXT --mias Min-k-prob Z-lib Perplexity`
- Override a MIA's default constructor parameters via `--configs.*` flags, e.g.
  `--configs.min-k-prob.k 5` or `--configs.rmia.z-sample-fraction 0.5` (see `mia run --help`).

## Architecture: core interfaces

Before adding code, find the interface it belongs to. **Extend an existing interface rather than
creating a parallel one.**

| Concept | Interface | Path |
|---|---|---|
| Use case (model + data + dataloader bundle) | `PanameUseCase` | `src/paname/use_case.py` |
| Registered use cases | one module per use case | `paname_use_cases/` (repo root) |
| Audit dataset (must have a `membership` column) | `PanameDataset` | `src/paname/io/dataset.py` |
| Dataset → batches | `DataloaderBuilder` (Protocol) | `src/paname/io/dataset.py` |
| Model capabilities (loss, logits, logprobs, labels…) | `*ModelWrapper` Protocols | `src/paname/signal_extraction/model_wrappers/base.py` |
| Wrapper + batch → signal | `SignalExtractor` | `src/paname/signal_extraction/extractors.py` |
| Membership inference attack | `SignalBasedAbstractMIA` (preferred), `AbstractMIA` (legacy) | `src/paname/extraction_techniques/mia/base.py` |
| Attack-model MIAs (learned classifier; Shokri shadow-model variant) | `AbstractAttackModelMIA`, `DirectAttackModelMIA`, `AttackModelWithShadowModelsMIA` | `src/paname/extraction_techniques/mia/attack_model.py` |
| Shadow-model likelihood attacks (LiRA, RMIA) | `AbstractLikelihoodRatioMIA` | `src/paname/extraction_techniques/mia/likelihood_ratio.py` |
| Shadow model pool | `AbstractShadowModelPool`, `LocalModelShadowModelPool` | `src/paname/extraction_techniques/mia/shadow_model_pool/` |
| Reconstruction attack | `AbstractReconstruction` | `src/paname/extraction_techniques/reconstruction/base.py` |
| Data perturbation | `AbstractPerturbator` | `src/paname/perturbators/base.py` |
| Results + metrics export | `ExtractionTechniqueResults`, `MIAResult` | `src/paname/metrics/` |
| CLI (`paname mia …`) registries | `MIA_REGISTRY`, `PANAME_USE_CASE_REGISTRY` | `src/paname/scripts/mia.py` |
| CLI (`paname discoverable-extraction …`) registry | `DISCOVERABLE_EXTRACTION_REGISTRY`, `FILTERED_DISCOVERABLE_EXTRACTION_USE_CASE_REGISTRY` | `src/paname/scripts/discoverable_extraction.py` |
| CLI (`paname reconstruction …`) registry | `RECONSTRUCTION_REGISTRY`, `RECONSTRUCTION_USE_CASE_REGISTRY` | `src/paname/scripts/reconstruction.py` |
| Report localisation (all user-facing report strings) | `Lexicon` (frozen dataclass), `LEXICON` (`{"en": ..., "fr": ...}`) | `src/paname/reporting/lang.py` |

The CLI is organized by extraction technique — `mia`, `discoverable-extraction` and
`reconstruction` — each exposing `list`, `run` and `use-cases` subcommands (the historical
flat `run-mia` / `list-mias` / `list-use-cases` names remain as aliases). Explore with
`uv run paname --help`, or per technique with e.g. `uv run paname mia --help`.

Conventions to follow:
- Attacks declare what they need from the model through a wrapper **Protocol** type, not a concrete class.
- New MIAs subclass `SignalBasedAbstractMIA`, which separates signal extraction from scoring so users can cache signals:
  - `_acquire_signals(mia_dataset, dataloader_builder)` extracts raw signals over the whole dataset and returns a `NamedTuple`;
  - `compute_mia_score_from_signals(...)` is a pure `@staticmethod` taking those signals (testable without any model);
  - tuning knobs (e.g. `k` in Min-K%) are exposed through the `_parameters` property.
  
  Use `AbstractMIA` (per-batch `compute_batch_mia_score`) only when the attack cannot be decomposed this way.
- Reference-free attacks set `requires_fitting = False` and make `fit_mia` a no-op.
- Numerical constants (`EPSILON`, `DIV_EPSILON`) and paths come from `src/paname/config.py`.
- New MIAs and MIA use cases must be registered in `src/paname/scripts/mia.py`
  (discoverable-extraction and reconstruction techniques/use cases have their own
  registries in `src/paname/scripts/discoverable_extraction.py` and `src/paname/scripts/reconstruction.py`).
- New final, concrete attacks must also be re-exported at the top level of their technique
  package (`src/paname/extraction_techniques/mia/__init__.py`,
  `src/paname/extraction_techniques/discoverable_extraction/__init__.py`), so that
  `from paname.extraction_techniques.<technique> import <Attack>` works. Base/abstract
  classes and internal plumbing stay behind deep imports (not top-level exports).

### Report localisation
Report text is not hard-coded in `src/paname/reporting/report.py`. Every user-facing string, whether Markdown
text or a matplotlib figure label (titles, headings, axis labels, legends, alt texts, defaults, disclaimer),
lives in `src/paname/reporting/lang.py`.
- `Lexicon` is a frozen dataclass with one field per string. `LEXICON: dict[str, Lexicon]` maps a language
  code to a complete instance.
- `_MIAReport.__post_init__` resolves `self.lexicon = LEXICON[language]` and raises `ValueError` for unknown
  codes. Render code then reads `lex.<field>`. `run_mia.py` also uses `LEXICON[report_language]` to build the
  default title.
- Some fields are templates filled with `str.format` at the call site: `header_line` and `disclaimer`
  (`{version}`, `{commit}`), `run_mia_title` (`{use_case_name}`, `{mias}`), `audit_set_summary`
  (`{n_samples}`, `{n_members}`, `{n_non_members}`), `roc_legend_entry` (`{name}`, `{auc}`). The comment above
  each field in `Lexicon` lists its placeholders; keep the same placeholders in every language.
- `metric_descriptions` maps each metric name to its description. `report.py` indexes it with every metric
  name in `MIAResult.metrics`, so **adding a metric requires adding its description in every language**,
  otherwise report generation raises `KeyError`.

To add a string: add a field to `Lexicon` (with a comment if it is a template), fill it in for **every** entry
of `LEXICON`, and use `lex.<field>` in `report.py`. Never put literals in `report.py`.

To add a language: add a complete `LEXICON["xx"]` entry **and** extend `ReportLanguage = Literal["en", "fr"]`
in `src/paname/scripts/run_mia.py` (it duplicates the `LEXICON` keys; otherwise the language is unreachable
from the CLI).

`tests/unit/test_reporting.py::test_generate_mia_report_language` loops over `LEXICON` and checks the strings
appear in the report; extend it when you add a section. Don't translate the disclaimer or other legal wording
on your own: keep it consistent across languages and ask a human to review it.

### When an interface looks wrong
Do **not** silently work around it, fork it, or change its signature inside an unrelated task.
Instead: stop, describe the flaw (file, symbol, why it's a problem, proposed fix), and ask the user.
If they agree, the fix goes in a **dedicated MR**, separate from the feature work.

## Tests

- **Unit tests** — no use cases, no network, no model downloads. Use mocks, tiny dummy
  `PanameDataset`s, fake wrappers implementing the Protocols, and the `*_from_signals` methods with
  hand-built arrays. Must run in seconds.
- **Functional tests** — end-to-end on real use cases from `paname_use_cases/` (small sizes).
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
- Don't duplicate helpers across `paname_use_cases/` or `examples/` — factor them into
  a shared helpers module in `paname_use_cases/utils/` (e.g. `sklearn_helpers.py`, `huggingface_text_helpers.py`)
  or into `src/paname/utils/`.
- Don't hard-code user-facing report text in `report.py` or `run_mia.py`; add it to `Lexicon` in `reporting/lang.py`.
- Don't bypass hooks with `--no-verify`.

<!-- How to handle knowledge / documentation ? Split what can be modified by AI and what should stay full human ? -->