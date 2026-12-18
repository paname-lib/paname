<!--
# SPDX-FileCopyrightText: 2026 PANAME Consortium (ANSSI, CNIL, Inria and PEReN)
#
# SPDX-License-Identifier: MIT
-->

# AGENTS.md — PANAME

Read this before changing code. Keep changes small, typed, and consistent with the interfaces below.

PANAME audits ML models for training-data leakage (membership inference, reconstruction and attribute
inference); see `README.md` for a user-facing overview. Human-facing process (issues, branches,
reviews), contributor setup and the dev commands live in `CONTRIBUTING.md`; install & usage in `README.md`.

## Commands

Tooling is `uv` (primary dev Python 3.11; CI also runs tests on 3.12–3.14).
Core dependencies (`torch`, `torchvision`) are in base project dependencies.

Install, optional extras and the `uv run poe` dev tasks (poethepoet, defined in
`[tool.poe.tasks]` of `pyproject.toml` — the single source of truth) are documented in
`README.md` and `CONTRIBUTING.md`; `uv run poe` lists them, and extra arguments are forwarded
(e.g. `uv run poe test-fast -k lira`).

- `uv run poe check` — **required before proposing any commit** (format → lint → typecheck → test-fast)
- Run an audit:
  `uv run paname mia run --use-case-name GPT2_WIKITEXT --mias Min-k-prob Z-lib Perplexity`
- Override a MIA's default constructor parameters via `--configs.*` flags, e.g.
  `--configs.min-k-prob.k 5` (see `uv run paname mia run --help`).

## Architecture: core interfaces

Before adding code, find the interface it belongs to. **Extend an existing interface rather than
creating a parallel one.**

Code contributions should be simple, readable, and prioritize **maintainability** over cleverness or
speculative generality. Add a new abstraction (interface, Protocol, base class) only when it directly
supports those goals — for example when it removes real duplication across several techniques or addresses
multiple issues at once — not for one-off use or anticipated future needs.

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
| Shadow-model likelihood-ratio attacks (LiRA, RMIA) | `AbstractLikelihoodRatioMIA` | `src/paname/extraction_techniques/mia/likelihood_ratio.py` |
| Shadow model pool | `AbstractShadowModelPool`, `LocalModelShadowModelPool` | `src/paname/extraction_techniques/mia/shadow_model_pool/` |
| Reconstruction attack | `AbstractReconstruction` | `src/paname/extraction_techniques/reconstruction/base.py` |
| Data perturbation | `AbstractPerturbator` | `src/paname/perturbators/base.py` |
| Results + metrics export | `ExtractionTechniqueResults`, `MIAResult` | `src/paname/metrics/` |
| Technique configuration (`--configs.*`) | `Configurable`, `build_config_container` | `src/paname/extraction_techniques/configurable.py` |
| CLI (`paname mia …`) registries | `MIA_REGISTRY`, `PANAME_USE_CASE_REGISTRY`, `STOCHASTIC_MIAS` | `src/paname/cli/mia.py` |
| CLI (`paname experimental discoverable-extraction …`) registry | `DISCOVERABLE_EXTRACTION_REGISTRY`, `FILTERED_DISCOVERABLE_EXTRACTION_USE_CASE_REGISTRY` | `src/paname/experimental/cli/discoverable_extraction.py` |
| CLI (`paname reconstruction …`) registry | `RECONSTRUCTION_REGISTRY`, `RECONSTRUCTION_USE_CASE_REGISTRY` | `src/paname/cli/reconstruction.py` |
| Report localisation (all user-facing report strings) | `Lexicon` (frozen dataclass), `LEXICON` (`{"en": ..., "fr": ...}`) | `src/paname/reporting/lang.py` |
| Technique guidance / taxonomy (validated by `tests/unit/test_guidance.py`) | `taxonomy.toml` | `docs/guidance/taxonomy.toml` |

The CLI is organized by extraction technique — `mia`, `experimental discoverable-extraction` and
`reconstruction` — each exposing `list`, `run` and `use-cases` subcommands. Explore with
`uv run paname --help`, or per technique with e.g. `uv run paname mia --help`.

Conventions to follow:
- Extraction techniques declare what they need from the model through a wrapper **Protocol** type, not a concrete class.
- New MIAs subclass `SignalBasedAbstractMIA`, which separates signal extraction from scoring so users can cache signals:
  - `_acquire_signals(mia_dataset, dataloader_builder)` extracts raw signals over the whole dataset and returns a `NamedTuple`;
  - `compute_mia_score_from_signals(...)` is a pure `@staticmethod` taking those signals (testable without any model);
  - tuning knobs (e.g. `k` in Min-K%) are exposed through the `_parameters` property.
  
  Use `AbstractMIA` (per-batch `compute_mia_score`) only when the extraction technique cannot be decomposed this way.
- Reference-free extraction techniques set `requires_fitting = False` and make `fit_mia` a no-op.
- Numerical constants (`EPSILON`, `DIV_EPSILON`) and paths come from `src/paname/config.py`.
- New MIAs and MIA use cases must be registered in `src/paname/cli/mia.py`
  (discoverable-extraction and reconstruction techniques/use cases have their own
  registries in `src/paname/experimental/cli/discoverable_extraction.py` and `src/paname/cli/reconstruction.py`).
- New final, concrete extraction techniques and model wrappers must also be re-exported at the top level of their
  package (`src/paname/extraction_techniques/mia/__init__.py`,
  `src/paname/extraction_techniques/reconstruction/__init__.py`,
  `src/paname/experimental/extraction_techniques/discoverable_extraction/__init__.py`, and
  `src/paname/signal_extraction/model_wrappers/__init__.py` which lazily re-exports optional-extra wrappers), so that
  `from paname.extraction_techniques.<technique> import <Technique>` works. Base/abstract
  classes and internal plumbing stay behind deep imports (not top-level exports).

### Report localisation
Report text is not hard-coded in `src/paname/reporting/report.py`. Every user-facing string, whether Markdown
text or a matplotlib figure label (titles, headings, axis labels, legends, alt texts, defaults, disclaimer),
lives in `src/paname/reporting/lang.py`.
- `Lexicon` is a frozen dataclass with one field per string. `LEXICON: dict[str, Lexicon]` maps a language
  code to a complete instance.
- `_MIAReport.__post_init__` resolves `self.lexicon = LEXICON[language]` and raises `ValueError` for unknown
  codes. Render code then reads `lex.<field>`. `cli/mia.py` also uses `LEXICON[report_language]` to build the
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
in `src/paname/cli/mia.py` (it duplicates the `LEXICON` keys; otherwise the language is unreachable
from the CLI).

`tests/unit/reporting/test_reporting.py::test_generate_mia_report_language` loops over `LEXICON` and checks the strings
appear in the report; extend it when you add a section. Don't translate the disclaimer or other legal wording
on your own: keep it consistent across languages and ask a human to review it.

### When an interface looks wrong
Do **not** silently work around it, fork it, or change its signature inside an unrelated task.
Instead: stop, describe the flaw (file, symbol, why it's a problem, proposed fix), and ask the user.
If they agree, the fix goes in a **dedicated PR**, separate from the feature work.
When modifying a core public interface, prefer a retro-compatible migration (keep the previous signature/symbol working with a `DeprecationWarning` stating the replacement and target removal version).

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
- Every new extraction technique, wrapper or extractor ships with unit tests; every new use case with at least one
  functional smoke test.
- Test behaviour through public interfaces, not private helpers.

## Commits and pull requests

Full process in `CONTRIBUTING.md`. The rules you must always follow:
- Branch name: `<issue_number>-<summary>`, created from `origin/main`. Every PR is linked to an issue.
- Commit message: a short purpose line, a blank line, then a description; end with `Fix #<issue_number>`.
- Add the trailer `Assisted-by: <tool / model name>` to every commit you generated or substantially edited.
- Keep PRs that touch core interfaces small and scoped to that interface change.

## Don't

- Don't add dependencies without asking.
- Don't download large models or datasets in unit tests.
- Don't duplicate helpers across `paname_use_cases/` or `examples/` — factor them into
  a shared helpers module in `paname_use_cases/utils/` (e.g. `sklearn_helpers.py`, `huggingface_text_helpers.py`)
  or into `src/paname/utils/`.
- Don't hard-code user-facing report text in `report.py` or `cli/mia.py`; add it to `Lexicon` in `reporting/lang.py`.
- Don't bypass hooks with `--no-verify`.

<!-- How to handle knowledge / documentation ? Split what can be modified by AI and what should stay full human ? -->
