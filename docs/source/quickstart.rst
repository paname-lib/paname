..
   SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
..
   SPDX-License-Identifier: LicenseRef-PanameLicense

Quickstart
==========

Notebooks
---------

Getting started notebooks for the library are available in the ``examples/cookbook/quickstart/`` directory.

The purpose of these notebooks is to give developers an initial idea of what can be done with PANAME.
They consist of step-by-step tutorials designed to help you master the library and its abstractions.

The following notebooks explain the process of building PANAME use cases and adapters:

- ``1.mias_clm.ipynb``: runs a simple MIA on an LLM. In this case, the MIA is performed via an overfitting check using perplexity (higher perplexity = less likely to belong to the training set). There are two variants:

  - ``1b.mias_clm_api.ipynb``: the same notebook, but accessing the language model via an API;
  - ``1c.mias_clm_gguf.ipynb``: the same notebook, with a model in GGUF format via ``llama.cpp``.

- ``2.mia_torchclassifier_w_shadow_models.ipynb``: performs a shadow model attack on a Torch-based image classifier.

- ``6.reconstruction_diffusion_carlini2023.ipynb``: extracts training images from a text-to-image diffusion model (Carlini et al., 2023) by generating many candidates per prompt and keeping those that form clusters of near-duplicates; the reconstructions are evaluated against the memorized images (requires ``--extra diffusion``).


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
