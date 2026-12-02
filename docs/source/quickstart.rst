..
   SPDX-FileCopyrightText: 2026 PANAME Consortium (ANSSI, CNIL, Inria and PEReN)
..
   SPDX-License-Identifier: MIT

Quickstart
==========

Notebooks
---------

Getting started notebooks for the library are available in the ``examples/cookbook/`` directory.

The purpose of these notebooks is to give developers an initial idea of what can be done with PANAME.
They consist of step-by-step tutorials designed to help you master the library and its abstractions.

The following notebooks explain how to build PANAME use cases and adapters, and run extractions:

- ``1.mia_getting_started.ipynb``: getting started with MIAs — loading data, training models and running a basic membership inference audit.

- ``2.mia_CLM_w_precomputed_workflow.ipynb``: runs MIAs on an overfitted GPT-2 model using a precomputed reference signal.

- ``2bis.mia_w_various_CLM_wrappers.ipynb``: applies the same MIA to an LLM served through different back-ends — a Hugging Face model, an OpenAI-compatible vLLM API, a GGUF model via llama.cpp, and in-process vLLM offline — showing that only the model wrapper changes while the rest of the pipeline stays identical.

- ``3.mia_torchclassifier_w_shadow_models.ipynb``: performs a shadow-model attack on a Torch-based image classifier.

- ``4.mia_w_custom_wrapper.ipynb``: shows how to build a custom wrapper to connect a model's signals to compatible extraction techniques.

- ``5.mia_evaluation_dataset_best_practices.ipynb``: best practices for building an MIA evaluation dataset (evaluation regimes, biases, …).

- ``6.mia_w_label_only_hopskip.ipynb``: label-only membership inference with the HopSkipJump attack.

- ``7.reconstruction_diffusion_carlini2023.ipynb``: extracts training images from a text-to-image diffusion model (Carlini et al., 2023) by generating many candidates per prompt and keeping those that form clusters of near-duplicates; the reconstructions are evaluated against the memorized images (requires ``--extra diffusion``).

- ``8.discoverable_extraction.ipynb``: generates ``(n, p)``-discoverable extraction curves for a local Hugging Face model.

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

   The CLI is organized by extraction technique (``mia``, ``discoverable-extraction``,
   ``reconstruction``), each with ``list``, ``run`` and ``use-cases`` subcommands; run
   ``uv run paname --help`` (or e.g. ``uv run paname mia --help``) to explore them.
