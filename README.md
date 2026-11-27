<!--
# SPDX-FileCopyrightText: 2026 PANAME Consortium (ANSSI, CNIL, Inria and PEReN)
#
# SPDX-License-Identifier: MIT
-->

<h1>PANAME : Privacy Auditing of AI Models</h1>

<p align="right"><strong><a href="README_FR.md">🇫🇷 Lire en français</a></strong></p>

<h2>Table of contents</h2>

[[_TOC_]]

# Overview

PANAME aims to facilitate the assessment of AI models' compliance with the GDPR by aggregating and standardizing the implementation of extraction techniques used to evaluate the memorization of personal data.

To this end, the library is designed to:

- define and implement abstractions that factor out the implementation of the various extraction techniques;
- make it easier and cheaper to run extraction techniques on production AI models;
- enable the contribution and standardization of new extraction techniques from the academic community.

In practice, extraction techniques fall into 3 categories:

- **Membership Inference Attacks (MIA)**: guess whether a sample was present in the training data (binary classification).
- **Attribute Inference Attacks (AIA)**: infer information about a potentially sensitive data column (*not yet implemented*).
- **Reconstruction Attacks (RA)**: reconstruct training samples.

These extraction techniques require varying degrees of prior knowledge (*priors*) and of access to the training data and the AI model, which is referred to as the **Threat Model**.
The performance of extraction techniques can vary depending on the Threat Model, which can help guide mitigation mechanisms in AI systems.

An introductory note on the theory of extraction testing is available at [this link](theory/Introduction.md) (in French).

## Context

**According to [EDPB Opinion 28/2024 of 17/12/2024](https://www.edpb.europa.eu/our-work-tools/our-documents/opinion-board-art-64/opinion-282024-certain-data-protection-aspects_en) and [the CNIL's practical guidance sheets](https://www.cnil.fr/fr/ia-analyser-le-statut-dun-modele-dia-au-regard-du-rgpd):**

*   AI models trained on personal data cannot, in all cases, be considered anonymous.
*   In most cases, an assessment must be carried out if the controller wishes to conclude that its model is anonymous.
*   In practice, this assessment must take into account the means reasonably likely to be used to re-identify personal data, which may include extraction techniques such as:
    *   Membership Inference Attacks;
    *   Attribute Inference Attacks;
    *   Reconstruction Attacks.
*   The level of testing to consider may depend on the context in which the AI model is developed and deployed.

# Installation

Clone the repository and access the project:

```bash
git clone https://code.peren.gouv.fr/peren/2025-paname/paname.git
cd paname
```

To install the project's dependencies with the `uv` package and project manager (v0.13.4):

```bash
uv sync
```

To install the dependencies needed for contributing (linting, documentation generation, etc.), add: `--dev --group docs`

## Special case for ONNX models

To run the use cases relying on ONNX, install the appropriate extra:
- `uv sync --extra onnx-cpu` (for CPU inference)
- `uv sync --extra onnx-gpu` (for GPU inference with CUDA, ⚠️ **unavailable** on macOS)

## Special case for diffusion attacks

To work with the diffusion use cases, you need to sync and run the tests with the `--extra diffusion` option:

```bash
uv sync --extra diffusion
```

## Special case for LLM inference engines

There are 4 implementations for LLM inference in PANAME:

- `transformers` (built on `torch`), installed by default;
- "OpenAI-compatible" APIs, also installed by default;
- GGUF models via llama.cpp: must be installed manually with `--extra gguf-llm` (to install a GPU-enabled build of llama.cpp, use the build flag `CMAKE_ARGS="-DGGML_CUDA=ON"`);
- models instantiated via vLLM in "offline inference" mode (not as an API, ⚠️ **unavailable** on macOS and on CPU): this also requires installing with `--extra vllm-llm`.

## Development environment with a container

To reproduce the development environment (CI & PEReN) we provide a Dockerfile with Python 3.11 and uv 0.13.4. Instead of Docker you can use [Podman](https://docs.podman.io/en/latest/#what-is-podman) by adding `alias docker=podman` beforehand:

```bash
docker build -t paname .
docker container run -it --rm paname:latest  # use the image you just built
```

Then, inside the container, install the dependencies:

```bash
uv sync --dev --group docs
```

## Documentation

To build the repository's Sphinx documentation (requires `--group docs`), run:

```bash
uv run poe docs
```

To clean previously generated documentation:

```bash
cd docs/ && uv run make clean
```

# Tests

To verify the installation, run:

```bash
uv run poe test       # runs most tests; suitable for CPU configurations
uv run poe test-all   # runs all tests, which is only possible with CUDA because of the dependencies
uv run poe test-fast  # runs only the tests that do not call Hugging Face
```

> Some tests use `pytest.importorskip` and will be automatically skipped if the corresponding optional dependencies (extras) are not installed. To enable these tests, install the appropriate extra as described in the [Installation](#installation) section (e.g. `--extra diffusion`, `--extra gguf-llm`, etc.).

These commands are [poethepoet](https://poethepoet.natn.io/) tasks defined in `pyproject.toml`; `uv run poe` lists them all (see also [`CONTRIBUTING.md`](CONTRIBUTING.md)).

> [!important]
> The instructions for the tests on the Jean Zay supercomputer are [here](examples/jean-zay/README.md).

# Usage examples

## Notebooks

Notebooks to get started with the library are available in the `examples/cookbook/` folder.

These notebooks aim to give developers a first idea of what can be done with **PANAME**. They are progressive tutorials for mastering the library and its abstractions.

The following notebooks explain how to build use cases, adapters (wrappers) and run extractions with PANAME:
- [`1.mia_getting_started.ipynb`](examples/cookbook/1.mia_getting_started.ipynb): getting started with MIAs — loading data, training models and running a basic membership inference audit.
- [`2.mia_CLM_w_precomputed_workflow.ipynb`](examples/cookbook/2.mia_CLM_w_precomputed_workflow.ipynb): runs MIAs on an overfitted GPT-2 model using a precomputed reference signal.
- [`2bis.mia_w_various_CLM_wrappers.ipynb`](examples/cookbook/2bis.mia_w_various_CLM_wrappers.ipynb): applies the same MIA to an LLM served through different back-ends — a Hugging Face model, an OpenAI-compatible API via vLLM, a GGUF model via llama.cpp and vLLM offline — showing that only the wrapper changes while the rest of the pipeline stays identical.
- [`3.mia_torchclassifier_w_shadow_models.ipynb`](examples/cookbook/3.mia_torchclassifier_w_shadow_models.ipynb): runs a shadow-model attack on a torch-based image classifier.
- [`4.mia_w_custom_wrapper.ipynb`](examples/cookbook/4.mia_w_custom_wrapper.ipynb): shows how to build a custom wrapper to connect a model's signals to compatible attacks.
- [`5.mia_evaluation_dataset_best_practices.ipynb`](examples/cookbook/5.mia_evaluation_dataset_best_practices.ipynb): best practices for building an MIA evaluation dataset (evaluation regimes, biases, …).
- [`6.mia_w_label_only_hopskip.ipynb`](examples/cookbook/6.mia_w_label_only_hopskip.ipynb): label-only membership inference with the HopSkipJump attack.
- [`7.reconstruction_diffusion_carlini2023.ipynb`](examples/cookbook/7.reconstruction_diffusion_carlini2023.ipynb): extracts training images from a text-to-image diffusion model (Carlini et al., 2023) by generating many candidates per prompt and keeping those that form clusters of near-duplicates; the reconstructions are evaluated against the memorized images (requires `--extra diffusion`).
- [`8.discoverable_extraction.ipynb`](examples/cookbook/8.discoverable_extraction.ipynb): generates `(n, p)`-discoverable extraction curves for a local Hugging Face model.

A few extra, unlisted scripts and notebooks live in [`examples/others/`](examples/others/). They are not part of the numbered tutorial series.

## Registered use cases

The [`paname_use_cases`](paname_use_cases/) folder offers examples of what needs to be implemented to run membership inference attacks on a given target model + dataset pair, in the `PanameUseCase` format defined in the script `src/paname/use_case.py`.

> [!warning]
> ⚠️ The models and datasets referenced by the `paname_use_cases` use cases are not redistributed with PANAME; they are downloaded from their original sources at run time. They remain subject to their own licensing terms, held by their respective rights holders, which take precedence over the repository's MIT license. Check their original license before use.

To run the `Loss` MIA on the pre-registered `SKLEARN_CLASSIFIER_SYNTHETIC` use case, run:

```bash
uv run paname mia run --use-case-name SKLEARN_CLASSIFIER_SYNTHETIC --mias Loss
```

You can override the constructor parameters of the extracted techniques through a
`--configs.<group>.*` clause (see `uv run paname <technique> run --help`):

```bash
uv run paname mia run --use-case-name GPT2_WIKITEXT --mias Min-k-prob RMIA \
    --configs.min-k-prob.k 5 --configs.rmia.z-sample-fraction 0.5
```

> [!note]
> A MIA may require more than the audit dataset and the target model. For example a calibration dataset, or additional proxy models. MIA-PanameUseCase compatibility is currently left to the user.

> [!note]
> The CLI is organized by extraction technique — `mia`, `discoverable-extraction` and
> `reconstruction` — each exposing `list`, `run` and `use-cases` subcommands.
> Use `uv run paname --help` to explore them (the historical `run-mia` / `list-mias` /
> `list-use-cases` commands remain available).

# Consortium

PANAME is a joint project of ANSSI, CNIL, INRIA and PEReN.

# License

This project is licensed under MIT. A full copy of the license
text can be found in the file [MIT.txt](LICENSES/MIT.txt).

## Logging

The CLI writes diagnostics to stderr at `INFO` level. Use `--log-level DEBUG` for
more detail and `--log-file output/audit.log` to also save records. Library users
control their own logging; imports no longer create log files. See
[logging configuration and migration](docs/source/logging.rst) for scripts, notebooks
and the existing `LOGGING_CONF_STR` setting.
