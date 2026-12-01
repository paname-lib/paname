..
   SPDX-FileCopyrightText: 2026 PANAME Consortium (ANSSI, CNIL, Inria and PEReN)
..
   SPDX-License-Identifier: MIT

Quickstart
==========

The following sections serve as guides to dive into the abstractions and objects of the library :

- :doc:`Dataset & dataloader <objects/data>`
- :doc:`Model wrappers <objects/model_wrapper>`
- :doc:`Extraction techniques <objects/extraction_techniques>`
- :doc:`Signal extractors <objects/signal_extractor>`
- :doc:`Reporting <objects/reporting>`

Examples
---------

Getting started examples for the library are available in the Examples
section of this documentation. These examples are the built notebooks present
in the ``examples/cookbook/`` directory. Feel free to open and run them instead of reading them.

The purpose of these notebooks is to give developers an initial idea of what can be done with PANAME.
They consist of step-by-step tutorials designed to help you master the library and its abstractions.

The following notebooks explain how to build PANAME use cases and adapters, and run extractions:

- :doc:`Notebook 1 - Getting started with MIAs <examples/1.mia_getting_started>`: loading data, training models and running a basic membership inference audit.

- :doc:`Notebook 2 - Running LLM MIAs on an overfitted GPT-2 model with a reference signal <examples/2.mia_CLM_w_precomputed_workflow>`: runs MIAs using a precomputed reference signal.

- :doc:`Notebook 2bis - LLM MIAs – Same Attack, Different Back‑ends <examples/2bis.mia_w_various_CLM_wrappers>`: applies the same MIA to an LLM served through different back-ends — a Hugging Face model, an OpenAI-compatible vLLM API, a GGUF model via llama.cpp, and in-process vLLM offline — showing that only the model wrapper changes while the rest of the pipeline stays identical.

- :doc:`Notebook 3 - Minimal shadow model MIA on torch classifier <examples/3.mia_torchclassifier_w_shadow_models>`: performs a shadow-model attack on a Torch-based image classifier.

- :doc:`Notebook 4 - Building a Custom Wrapper <examples/4.mia_w_custom_wrapper>`: shows how to build a custom wrapper to connect a model's signals to compatible attacks.

- :doc:`Notebook 5 - Best practices for building an MIA evaluation dataset <examples/5.mia_evaluation_dataset_best_practices>`: best practices for building an MIA evaluation dataset (evaluation regimes, biases, …).

- :doc:`Notebook 6 - Label-only membership inference with HopSkipJump <examples/6.mia_w_label_only_hopskip>`: label-only membership inference with the HopSkipJump attack.

- :doc:`Notebook 7 - Extracting training data from a diffusion model (Carlini et al. 2023) <examples/7.reconstruction_diffusion_carlini2023>`: extracts training images from a text-to-image diffusion model by generating many candidates per prompt and keeping those that form clusters of near-duplicates; the reconstructions are evaluated against the memorized images (requires ``--extra diffusion``).

- :doc:`Notebook 8 - Discoverable extraction curves for a local Hugging Face model <examples/8.discoverable_extraction>`: generates ``(n, p)``-discoverable extraction curves.

Beyond the numbered series, a few extra, non-tutorial scripts and notebooks live in ``examples/others/``.


Registered use-cases
--------------------

The ``paname_use_cases`` directory provides examples of what needs to be implemented to execute
membership inference attacks on a target model and dataset pair, in the ``PanameUseCase``
format defined in the ``src/paname/use_case.py`` script.

To run the ``Loss`` MIA on the pre-registered use-case ``SKLEARN_CLASSIFIER_SYNTHETIC`` run:

.. code-block:: bash

   uv run paname mia run --use-case-name SKLEARN_CLASSIFIER_SYNTHETIC --mias Loss

   # Override the default constructor parameters of selected techniques with
   # a ``--configs.<group>.*`` clause (see ``uv run paname <technique> run --help``).
   uv run paname mia run --use-case-name GPT2_WIKITEXT --mias Min-k-prob RMIA \
       --configs.min-k-prob.k 5 --configs.rmia.z-sample-fraction 0.5

.. note::

   An MIA may require more than just the audit dataset and the target model.
   For example, a calibration dataset or additional proxy models. MIA-PanameUseCase
   compatibility is currently the user’s responsibility.

.. note::

   The CLI is organized by extraction technique (``mia`` and ``reconstruction``), each
   with ``list``, ``run`` and ``use-cases`` subcommands, plus an ``experimental`` group
   for rougher techniques (e.g. ``discoverable-extraction``) whose API is subject to
   change; run ``uv run paname --help`` (or e.g. ``uv run paname mia --help``) to
   explore them.
