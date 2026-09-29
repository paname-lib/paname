# AGENTS.md — PANAME

PANAME audits ML models for training-data leakage: membership inference attacks (MIAs) and
reconstruction attacks, run against wrapped target models on user-defined use cases.

Read this before changing code. Keep changes small, typed, and consistent with the interfaces below.

## Commands

Tooling is `uv` (0.9.11). **A hardware extra is mandatory** (`torch`, `onnxruntime` ship
hardware-specific wheels): one of `cpu`, `mac`, `cu126`, `cu130`, plus `diffusion` if needed.
Pass the **same extra to every `uv run`**, otherwise uv may silently reinstall CPU wheels
(symptom: `Installed version does not match resolved version for torchvision: 0.26.0+cu130 vs. 0.26.0`).
Below, `$EXTRA` stands for that extra, e.g. `EXTRA=cpu`.

- Install (contributor): `uv sync --extra $EXTRA --all-groups`
- Optional LLM backends: `--extra gguf-llm` (llama.cpp; GPU build needs `CMAKE_ARGS="-DGGML_CUDA=ON"`),
  `--extra vllm-llm` (vLLM offline — **not available on macOS or CPU**). Don't install these unless the task needs them.
- Format: `uv run --extra $EXTRA ruff format .`
- Lint: `uv run --extra $EXTRA ruff check . --fix`
- Type check: `uv run --extra $EXTRA pyright .`
- Fast tests (no Hugging Face downloads): `uv run --extra $EXTRA pytest tests/ -k "not huggingface"`
- Full tests: `uv run --extra $EXTRA pytest tests/`
- Run an audit: `uv run --extra $EXTRA python scripts/run_mia.py run-mia --use-case-name GPT2_WIKITEXT --mias Min-k-prob Z-lib Perplexity`
- Docs: `cd docs && uv run make html`

Before proposing any commit: format, lint, pyright, and the fast tests must all pass.
Run the full suite when touching model wrappers, use cases, or anything Hugging Face–related.
If you don't know which extra the user's machine needs, ask — don't guess `cu*`.

## Architecture: core interfaces

Before adding code, find the interface it belongs to. **Extend an existing interface rather than
creating a parallel one.**

| Concept | Interface | Path |
|---|---|---|
| Use case (model + data + dataloader bundle) | `PanameUseCase` | `src/paname/use_case.py` |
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
| CLI registries | `MIA_REGISTRY`, `PANAME_USE_CASE_REGISTRY` | `scripts/run_mia.py` |

Conventions to follow:
- Attacks declare what they need from the model through a wrapper **Protocol** type, not a concrete class.
- Each MIA exposes a pure `compute_mia_score_from_signals(...)` (testable without any model) and a
  `compute_batch_mia_score(batch)` that extracts signals then delegates to it.
- Reference-free attacks set `requires_fitting = False` and make `fit_mia` a no-op.
- Numerical constants (`EPSILON`, `DIV_EPSILON`) and paths come from `src/paname/config.py`.
- New MIAs and use cases must be registered in `scripts/run_mia.py`.

### When an interface looks wrong
Do **not** silently work around it, fork it, or change its signature inside an unrelated task.
Instead: stop, describe the flaw (file, symbol, why it's a problem, proposed fix), and ask the user.
If they agree, the fix goes in a **dedicated MR**, separate from the feature work.

## Tests

- **Unit tests** — no use cases, no network, no model downloads. Use mocks, tiny dummy
  `MIADataset`s, fake wrappers implementing the Protocols, and the `*_from_signals` methods with
  hand-built arrays. Must run in seconds.
- **Functional tests** — end-to-end on real use cases from `use_cases/` (small sizes). Any test that
  downloads from Hugging Face must have `huggingface` in its name/node id so that
  `-k "not huggingface"` keeps the fast suite offline.
- Every new attack, wrapper or extractor ships with unit tests; every new use case with at least one
  functional smoke test.
- Test behaviour through public interfaces, not private helpers.

## Commits and merge requests

- Follow existing commit style (`git log --oneline -20`).
- Any commit or MR where AI generated or substantially edited content must carry the trailer:

  ```
  Assisted-by: <tool / model name>
  ```

  In the MR description, say which parts were AI-assisted.
- Contributions go through a GitLab fork (`code.peren.gouv.fr`): sync with `upstream-paname/main`,
  push to the fork, open the MR against the main PANAME repo.
- One concern per MR. Refactors, interface changes and features go in separate MRs.
- Never commit model weights, datasets, cache dirs or `output/`.

## Don't

- Don't add dependencies without asking.
- Don't download large models or datasets in unit tests.
- Don't duplicate helpers across `use_cases/` or `examples/` — factor them into
  `use_cases/*_helpers.py` or `src/paname/utils/`.
- Don't edit docs, generated reports or `docs/source/conf.py` unless asked.
