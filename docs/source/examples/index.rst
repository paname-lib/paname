..
   SPDX-FileCopyrightText: 2026 PANAME Consortium (ANSSI, CNIL, Inria and PEReN)
..
   SPDX-License-Identifier: MIT

Step-by-step examples
=====================


These step-by-step examples are the built notebooks present in the ``examples/cookbook/``
directory that explain how to build PANAME use cases and adapters, and
run extractions:

1. :doc:`Getting started with MIAs <1.mia_getting_started>` — loading data, training a model, and running a first audit
2. :doc:`LLM MIAs on GPT-2 with a precomputed reference signal <2.mia_CLM_w_precomputed_workflow>`
3. :doc:`LLM MIAs across different back-ends <2bis.mia_w_various_CLM_wrappers>` — Hugging Face, vLLM (API and offline), and llama.cpp (GGUF)
4. :doc:`Shadow-model MIA on a PyTorch image classifier <3.mia_torchclassifier_w_shadow_models>`
5. :doc:`Building a custom model wrapper <4.mia_w_custom_wrapper>`
6. :doc:`Best practices for building an MIA evaluation dataset <5.mia_evaluation_dataset_best_practices>` — evaluation regimes and common biases
7. :doc:`Label-only MIA with HopSkipJump <6.mia_w_label_only_hopskip>`
8. :doc:`Extracting training data from a diffusion model (Carlini et al., 2023) <7.reconstruction_diffusion_carlini2023>` — requires ``--extra diffusion``
9. :doc:`Discoverable extraction curves for a local Hugging Face model <8.discoverable_extraction>`

Beyond the numbered series, a few extra, non-tutorial scripts and notebooks live
in ``examples/others/``. To run any notebook, follow :doc:`../installation` and
open the ``.ipynb`` files in Jupyter from the cloned repository.

.. toctree::
   :hidden:
   :titlesonly:

   1.mia_getting_started
   2.mia_CLM_w_precomputed_workflow
   2bis.mia_w_various_CLM_wrappers
   3.mia_torchclassifier_w_shadow_models
   4.mia_w_custom_wrapper
   5.mia_evaluation_dataset_best_practices
   6.mia_w_label_only_hopskip
   7.reconstruction_diffusion_carlini2023
   8.discoverable_extraction
