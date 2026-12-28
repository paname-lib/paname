<!--
# SPDX-FileCopyrightText: 2026 PANAME Consortium (ANSSI, CNIL, Inria and PEReN)
#
# SPDX-License-Identifier: MIT
-->

<p align="center">
  <img
    src="assets/logo/Paname_dark.svg#gh-dark-mode-only"
    alt="PANAME Logo"
    width="600"
  />
  <img
    src="assets/logo/Paname_rvb.svg#gh-light-mode-only"
    alt="PANAME Logo"
    width="600"
  />
</p>

<h1 align="center">PANAME : Privacy Auditing of AI Models</h1>
<p align="center">
    <a href="https://github.com/paname-lib/paname/actions/workflows/documentation.yml"><img src="https://github.com/paname-lib/paname/actions/workflows/documentation.yml/badge.svg"></a>
    <a href="https://github.com/paname-lib/paname/actions/workflows/ci.yml"><img src="https://github.com/paname-lib/paname/actions/workflows/ci.yml/badge.svg"></a>
    <a href="https://github.com/paname-lib/paname/actions/workflows/linting.yml"><img src="https://github.com/paname-lib/paname/actions/workflows/linting.yml/badge.svg"></a>
    <a href="https://pypi.org/project/paname/"><img src="https://img.shields.io/pypi/v/paname.svg"></a>
</p>


<p align="right"><strong><a href="README_FR.md">Lire en français</a></strong></p>

# Overview

PANAME aims at facilitating the evaluation of AI models' memorization of their
training data, by aggregating and standardizing data extraction techniques.
This standardization will help researchers investigate new methods and unify
reporting on them. For data controllers, this evaluation can be mandatory in certain situations under
[personal data protection laws such as
GDPR](https://www.edpb.europa.eu/documents/opinion-of-the-board-art-64/opinion-282024-on-certain-data-protection-aspects-related-to_en). PANAME aims to help them implementing some of these techniques at a lower cost.

To these ends, the library is designed to:

- define and implement abstractions that factor out the implementation of the various extraction techniques;
- make it easier and cheaper to run extraction techniques on production AI models;
- enable the contribution and standardization of new extraction techniques from the academic community.

In practice, extraction techniques fall into 2 categories:

- **Membership Inference Attacks (MIA)**: guess whether a sample was present in the training data (binary classification).
- **Reconstruction Attacks (RA)**: reconstruct training samples.

> **Note**: **Attribute Inference Attacks**, which infer information about a potentially sensitive data column, are not yet implemented in the library.

These extraction techniques require varying degrees of prior knowledge (*priors*) and of access to the training data and the AI model, which is referred to as the **Threat Model**.
The performance of extraction techniques can vary depending on the Threat Model, which can help guide mitigation mechanisms in AI systems.

An introductory note on the theory of extraction testing is available in the [documentation](docs/source/theory.rst).

## Context

**According to [EDPB Opinion 28/2024 of 17/12/2024](https://www.edpb.europa.eu/our-work-tools/our-documents/opinion-board-art-64/opinion-282024-certain-data-protection-aspects_en) and [the CNIL's practical guidance sheets](https://www.cnil.fr/fr/ia-analyser-le-statut-dun-modele-dia-au-regard-du-rgpd):**

*   AI models trained on personal data cannot, in all cases, be considered anonymous.
*   In most cases, an assessment must be carried out if the controller wishes to conclude that its model is anonymous.
*   In practice, this assessment must take into account the means reasonably likely to be used to re-identify personal data, which may include extraction techniques such as:
    *   Membership Inference Attacks;
    *   Attribute Inference Attacks;
    *   Reconstruction Attacks.
*   The level of testing to consider may depend on the context in which the AI model is developed and deployed.

## Legal notice

PANAME is a technical decision-making tool that aims to help assess whether AI models memorize personal data.
Neither PANAME itself, nor its use cases, nor any output it generates (including audit reports and scores)
constitute a legal opinion, an endorsement, or a certification of compliance with the GDPR or any other legal
obligation. In particular, no output of PANAME is issued or validated by the PANAME Consortium (ANSSI, CNIL,
Inria and PEReN) or by any of its members. PANAME is provided "as is" under the MIT license; the user remains
solely responsible for the interpretation and use of its outputs.

# Installation

## Install with PyPI

You can easily install the most recent release using [PyPI](https://pypi.org/project/paname/) with,

```bash
pip install paname              # base
pip install 'paname[onnx-cpu]'  # ONNX support (CPU)
pip install 'paname[onnx-gpu]'  # ONNX support (GPU)
pip install 'paname[diffusion]' # diffusion attacks
pip install 'paname[gguf-llm]'  # GGUF LLM support
pip install 'paname[vllm-llm]'  # vLLM support (CUDA)
```

## Install by source

Clone the repository and access the project:

```bash
git clone https://github.com/paname-lib/paname.git
cd paname
```

To install the project's dependencies with the `uv` package and project manager (v0.13.4):

```bash
uv sync
```

To install the dependencies needed for contributing (linting, documentation generation, etc.), add: `--dev --group docs`

### Special case for ONNX models

To run the use cases relying on ONNX, install the appropriate extra:
- `uv sync --extra onnx-cpu` (for CPU inference)
- `uv sync --extra onnx-gpu` (for GPU inference with CUDA, ⚠️ **unavailable** on macOS)

### Special case for diffusion extraction techniques

To work with the diffusion use cases, you need to sync and run the tests with the `--extra diffusion` option:

```bash
uv sync --extra diffusion
```

### Special case for LLM inference engines

There are 4 implementations for LLM inference in PANAME:

- `transformers` (built on `torch`), installed by default;
- "OpenAI-compatible" APIs, also installed by default;
- GGUF models via llama.cpp: must be installed manually with `--extra gguf-llm` (to install a GPU-enabled build of llama.cpp, use the build flag `CMAKE_ARGS="-DGGML_CUDA=ON"`);
- models instantiated via vLLM in "offline inference" mode (not as an API, ⚠️ **unavailable** on macOS and on CPU): this also requires installing with `--extra vllm-llm`.

## Development environment with a container

A Dockerfile is provided to reproduce the development environment (Python 3.11, uv 0.13.4) :

```bash
docker build -t paname . # or podman
docker container run -it --rm paname:latest
```

# Documentation

Documentation is available on [paname-lib.github.io/docs](https://paname-lib.github.io/docs/). You can also build it locally using :

```bash
uv run poe docs # for english version
uv run poe docs-fr # for french version
```

# Tests

The test suite is documented in [`CONTRIBUTING.md`](CONTRIBUTING.md). For development from a
source checkout, after installing the development dependencies:

```bash
uv run poe test-fast  # tests that do not call Hugging Face; suitable for CPU configurations
uv run poe test-all   # all tests, which is only possible with CUDA because of the dependencies
```

# Usage examples

## Notebooks

Notebooks to get started with the library are available in the `examples/cookbook/` folder.

These notebooks aim to give developers a first idea of what can be done with **PANAME**. They are progressive tutorials for mastering the library and its abstractions.

The following notebooks explain how to build use cases, adapters (wrappers) and run extractions with PANAME:
- [`1.mia_getting_started.ipynb`](examples/cookbook/1.mia_getting_started.ipynb): getting started with MIAs — loading data, training models and running a basic membership inference audit.
- [`2.mia_CLM_w_precomputed_workflow.ipynb`](examples/cookbook/2.mia_CLM_w_precomputed_workflow.ipynb): runs MIAs on an overfitted GPT-2 model using a precomputed reference signal.
- [`2bis.mia_w_various_CLM_wrappers.ipynb`](examples/cookbook/2bis.mia_w_various_CLM_wrappers.ipynb): applies the same MIA to an LLM served through different back-ends — a Hugging Face model, an OpenAI-compatible API via vLLM, a GGUF model via llama.cpp and vLLM offline — showing that only the wrapper changes while the rest of the pipeline stays identical.
- [`3.mia_torchclassifier_w_shadow_models.ipynb`](examples/cookbook/3.mia_torchclassifier_w_shadow_models.ipynb): runs a shadow-model attack on a torch-based image classifier.
- [`4.mia_w_custom_wrapper.ipynb`](examples/cookbook/4.mia_w_custom_wrapper.ipynb): shows how to build a custom wrapper to connect a model's signals to compatible extraction techniques.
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
paname mia run --use-case-name SKLEARN_CLASSIFIER_SYNTHETIC --mias Loss
```

You can override the constructor parameters of the extracted techniques through a
`--configs.<group>.*` clause (see `paname <technique> run --help`):

```bash
paname mia run --use-case-name GPT2_WIKITEXT --mias Min-k-prob Perplexity \
    --configs.min-k-prob.k 5
```

> [!note]
> A MIA may require more than the audit dataset and the target model. For example a calibration dataset, or additional proxy models. MIA-PanameUseCase compatibility is currently left to the user.

> [!note]
> The CLI is organized by extraction technique — `mia` and `reconstruction` each
> expose `list`, `run` and `use-cases` subcommands, and `experimental` groups
> rougher techniques (e.g. `discoverable-extraction`) whose API is subject to change.
> Use `paname --help` to explore them.

# Contributing

Public contributions are not open yet: they will be possible only once the Contributor License
Agreement (CLA) is finalized — progress is tracked on
[issue #792](https://github.com/paname-lib/paname/issues/792).

In the meantime, PANAME is developed and maintained by the PANAME Consortium (ANSSI, CNIL, Inria and
PEReN), and is made public through this repository. The contribution process is described in
[`CONTRIBUTING.md`](CONTRIBUTING.md).

# API stability

PANAME is still a work in progress. Our goal is to keep core public interfaces (`paname.*`) stable, though minor
changes—and occasionally deeper architectural changes—may still occur as the library evolves. Features under
`paname.experimental` (and `paname experimental ...` CLI commands) are explicitly unstable and may change or be
removed without notice.

# Consortium

PANAME is a joint project of ANSSI, CNIL, Inria and PEReN.

# Citation

Please add citations to the following paper if you use Paname in a scientific project :

> Couronné, R., Berkouk, N., Marion, B., Rojas Balderrama, J., Bellet, A., Boutet, A., Bordes, P., Cebere, T., Charbonnier, N., Dagréou, M., Darricau, T., Dashyan, G., Darous, R., Defréville, G., Eichler, C., Gorelick, M., Larroche, C., Magnana, L., Mania, H., Maouche, M., Brachemi Meftah, H., Pichon, C., Seimandi, T., & Serrano, L. (2026). *PANAME: An Open-Source Library for Evaluating the Privacy of AI Models*. arXiv:2612.07943. https://arxiv.org/abs/2612.07943

[Bibtex entry](/CITATION.bib):

```bib
@misc{paname_paper,
      title={PANAME: An Open-Source Library for Evaluating the Privacy of AI Models}, 
      author={Raphaël Couronné and Nicolas Berkouk and Benoît Marion and Javier Rojas Balderrama and Aurélien Bellet and Antoine Boutet and Patrick Bordes and Tudor Cebere and Nicolas Charbonnier and Mathieu Dagréou and Thomas Darricau and Gohar Dashyan and Romain Darous and Gaspard Defréville and Cédric Eichler and Micha Gorelick and Corentin Larroche and Lucas Magnana and Hugo Mania and Mohamed Maouche and Hanene Brachemi Meftah and César Pichon and Tom Seimandi and Lucas Serrano},
      year={2026},
      eprint={2612.07943},
      archivePrefix={arXiv},
      primaryClass={cs.CR},
      url={https://arxiv.org/abs/2612.07943}, 
}
```

# Acknowledgment

This work was (partially) funded by the National Research Agency under the France 2030 program, with the reference ANR-25-APEV-0001.

# License

This project is licensed under MIT. A full copy of the license
text can be found in the file [MIT.txt](LICENSES/MIT.txt).
