..
   SPDX-FileCopyrightText: 2026 PANAME Consortium (ANSSI, CNIL, Inria and PEReN)
..
   SPDX-License-Identifier: MIT

Quickstart
==========

The following sections serve as guides to dive into the abstractions and objects of the library :

- :doc:`Dataset and dataloader <objects/data>`
- :doc:`Model wrapper <objects/model_wrapper>`
- :doc:`Signal extractors <objects/signal_extractor>`
- :doc:`Extraction techniques <objects/extraction_techniques>`
- :doc:`Results and reporting <objects/reporting>`

Examples
---------

Getting started examples for the library are available in the Examples
section of this documentation. These examples are the built notebooks present
in the ``examples/cookbook/`` directory. Feel free to open and run them instead of reading them.

The purpose of these notebooks is to give developers an initial idea of what can be done with PANAME.
They consist of step-by-step tutorials designed to help you master the library and its abstractions.

The following notebooks explain how to build PANAME use cases and adapters, and run extractions:

- :doc:`Running MIAs for causal language models <examples/cookbook/quickstart/2.mias_clm>`: runs a simple MIA on an LLM. In this case, the MIA is performed via an overfitting check using perplexity (higher perplexity = less likely to belong to the training set). There are two variants:

  - :doc:`Perplexity MIA for causal language models (with served API) <examples/cookbook/quickstart/2b.mias_clm_api>`: the same notebook, but accessing the language model via an API;
  - :doc:`Perplexity MIA for causal language models (with GGUF) <examples/cookbook/quickstart/2c.mias_clm_gguf>`: the same notebook, with a model in GGUF format via ``llama.cpp``.

- :doc:`Minimal shadow model MIA on torch classifier <examples/cookbook/quickstart/3.mia_torchclassifier_w_shadow_models>`: performs a shadow model attack on a Torch-based image classifier.

- :doc:`Extracting training data from a diffusion model <examples/cookbook/quickstart/6.reconstruction_diffusion_carlini2023>`: extracts training images from a text-to-image diffusion model (Carlini et al., 2023) by generating many candidates per prompt and keeping those that form clusters of near-duplicates; the reconstructions are evaluated against the memorized images (requires ``--extra diffusion``).


Registered use-cases
--------------------

The ``paname_use_cases`` directory provides examples of what needs to be implemented to execute
membership inference attacks on a target model and dataset pair, in the ``PanameUseCase``
format defined in the ``src/paname/use_case.py`` script.

To run the ``Loss`` MIA attack on the pre-registered use-case ``SKLEARN_CLASSIFIER_SYNTHETIC`` run:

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
