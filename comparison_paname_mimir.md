# Comparison: Paname vs MIMIR

## Overview

| | **Paname** | **MIMIR** |
|---|---|---|
| **Purpose** | GDPR/RGPD privacy conformity assessment of ML models | Measuring memorization in LLMs via MIA |
| **Scope** | Multi-modality (NLP, tabular, vision) | LLM-only |
| **Attack types** | MIA, AIA, Reconstruction (MIA implemented so far) | MIA only |
| **License** | MIT | MIT |
| **Python** | >= 3.11 | >= 3.9 |
| **Origin** | Joint project: ANSSI, CNIL, INRIA, PEReN | Academic paper (COLM 2024) |

---

## Architecture

### Paname
- **Layout:** `src/paname/` with clear module separation: `extraction_techniques/`, `signal_extraction/`, `metrics/`, `reporting/`, `io/`, `use_cases/`
- **Design:** Abstract base classes with mixin-based model wrappers. Signal extraction is decoupled from attack logic.
- **Config:** Pydantic + pydantic-settings
- **CLI:** `tyro`-based subcommand interface (`scripts/run_mia.py`)
- **Orchestration:** `mia_runner.run_mia_audit()` runs a list of MIAs against a use case and produces a report

### MIMIR
- **Layout:** Flat `mimir/` package with `attacks/` subfolder
- **Design:** Monolithic `run.py` (~29KB) orchestrates everything: model loading, attack execution, metric computation
- **Config:** Dataclasses + `simple_parsing`, JSON config files
- **CLI:** Single `run.py` entry point with `--config` flag
- **Orchestration:** All logic in `run.py` main function

**Key difference:** Paname is modular and extensible by design (registry pattern, abstract classes, use cases). MIMIR is a research prototype organized around a single script.

---

## Supported Models

| Model type | **Paname** | **MIMIR** |
|---|---|---|
| HuggingFace CLM | Yes | Yes |
| HuggingFace MLM | Yes | No |
| Scikit-learn | Yes | No |
| PyTorch classifiers | Yes | No |
| ONNX | Yes | No |
| OpenAI API | No | Yes |
| GPT-Neo/J, Llama, OLMo, StableLM | Via HF wrapper | Explicit support |

**Key difference:** Paname supports multiple ML modalities (text, tabular, vision). MIMIR is LLM-focused but supports the OpenAI API.

---

## MIA Implementations

| Attack | **Paname** | **MIMIR** |
|---|---|---|
| Loss | Yes | Yes |
| Perplexity | Yes | No (subsummed by Loss) |
| Zlib | Yes | Yes |
| Min-K% Prob | Yes | Yes |
| Min-K%++ | No | Yes |
| Neighborhood | No | Yes |
| Reference-based | No | Yes |
| Gradient Norm | No | Yes |
| ReCaLL | No | Yes |
| DC-PDD | No | Yes |
| Shadow model (Shokri 2017) | Yes | No |
| LiRA (Carlini 2022) | Yes | No |
| RMIA | Yes | No |

**Key difference:** MIMIR has more score-based/reference-based attacks suited to LLMs. Paname has shadow-model-based attacks (LiRA, RMIA, Shokri) that are model-agnostic and applicable beyond LLMs.

---

## Signal Extraction

### Paname
- Explicit `signal_extraction/` module with typed extractors
- Mixin-based model wrappers (`HasLoss`, `HasLogits`, `HasGradients`, etc.)
- Signals are first-class objects, decoupled from attacks
- Supports: loss, logits, causal probabilities, loss gradients

### MIMIR
- Signal computation lives inside `Model` class (`models.py`)
- `get_ll()`, `get_ref()`, `get_lls()` methods on model
- Tightly coupled to LLM token-level computation
- Supports: log-likelihood, token probabilities, reference model likelihoods, gradients

**Key difference:** Paname's signal layer is reusable across model types and attacks. MIMIR's is LLM-specific and embedded in model classes.

---

## Metrics

| Metric | **Paname** | **MIMIR** |
|---|---|---|
| ROC-AUC | Yes | Yes |
| TPR @ low FPR | Yes (1%, 0.01%) | Yes |
| Average Precision | Yes | Yes |
| PR-AUC | No | Yes |
| Bootstrap CI | No | Yes |

---

## Datasets

### Paname
- `MIADataset` wrapper around HuggingFace Arrow datasets
- Requires explicit `membership` column
- Use case system pre-configures dataset + model pairs (e.g., `GPT2_WIKITEXT`)

### MIMIR
- Custom dataset loading from The Pile (ArXiv, GitHub, Wikipedia, PubMed, etc.), XSum, Writing Prompts, WMT16
- Word count / token filtering
- Neighbor generation and caching for the neighborhood attack
- HuggingFace hub integration (`iamgroot42/mimir`)

**Key difference:** MIMIR ships with rich dataset tooling for LLM memorization studies. Paname's dataset handling is generic and model-agnostic but requires more user setup.

---

## Reporting

### Paname
- `generate_mia_report()` produces Markdown + ROC/score distribution plots
- Structured `MIAResult` objects with automatic metric computation

### MIMIR
- ROC curve and histogram plotting utilities
- Results saved as raw files in `results/` directories
- No structured report generation

---

## Testing

| | **Paname** | **MIMIR** |
|---|---|---|
| Framework | pytest | pytest |
| Unit tests | ~10 test files covering wrappers, metrics, datasets, shadow models | 1 test file (mostly TODO) |
| Functional tests | End-to-end MIA runs on sklearn + HuggingFace | None |
| CI | Pre-commit hooks (black, flake8, pylint, isort, pyright) | GitHub Actions (CPU-only PyTorch) |
| Coverage | pytest-cov | No |

**Key difference:** Paname has significantly more mature testing. MIMIR's tests are largely stubs.

---

## Summary

| Dimension | **Paname** | **MIMIR** |
|---|---|---|
| **Maturity** | Production-oriented framework | Research prototype |
| **Extensibility** | High (abstract classes, registries, use cases) | Low (monolithic script) |
| **Model coverage** | Broad (LLM, tabular, vision, ONNX) | Deep (LLM-only, including API models) |
| **Attack breadth** | Fewer but model-agnostic (shadow-based) | More LLM-specific attacks (9 total) |
| **Code quality** | Linted, typed, tested | Functional but less structured |
| **Use case** | Regulatory compliance audits | Academic memorization research |

Paname and MIMIR are complementary: Paname provides the multi-modal framework and compliance-oriented structure, while MIMIR offers a richer set of LLM-specific MIA implementations. Integrating MIMIR's attacks into Paname's architecture (already hinted at by `src/paname/zoo/mimir`) would combine the strengths of both.
