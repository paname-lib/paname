..
   SPDX-FileCopyrightText: 2026 PANAME Consortium (ANSSI, CNIL, Inria and PEReN)
..
   SPDX-License-Identifier: MIT

Guide to using PANAME on your use case
======================================

Already have a model and a use case in mind? Start with your wrapper or tool,
then describe your task, model access
and available resources to find suitable extraction techniques and examples
to adapt to your own model and data. You can always choose **I don't know**.

If you are new to PANAME, begin with :doc:`installation` and :doc:`quickstart`
to learn the library through a worked example, then return to this guide
when you are ready to apply it to your own use case.

No model is loaded, no audit is run, and your answers stay in this page.
Your tool determines the available tasks and wrappers. The selected wrapper's
implemented signals constrain the questions about capabilities and resources,
as well as the suggested techniques. If you choose another tool or do not know
which one you use, the guide keeps all tasks available and leaves wrapper
compatibility to be checked.

Within each compatibility level, the guide lists MIAs that score signals without
training an attack classifier first, ordered by the qualitative computational
costs described in the attack docstrings. Learned classifiers and extraction
approaches follow. The cost summaries distinguish a single inference pass,
repeated queries and additional model training; they are not runtime estimates
or a ranking of attack effectiveness.

.. important::

   This guide is only indicative. In the context of a compliance audit,
   the user remains fully responsible for determining the techniques that
   should be employed to test a model.

.. paname-guidance::

.. raw:: html

   <noscript><p>The interactive guide needs JavaScript. You can use the starting points below instead.</p></noscript>

Prefer to browse?
-----------------

* **Try a text model:** `language model notebook <https://code.peren.gouv.fr/peren/2025-paname/paname/-/blob/sprintv2/examples/cookbook/2.mia_CLM_w_precomputed_workflow.ipynb?ref_type=heads>`_.
* **Try an image classifier:** `classifier notebook <https://code.peren.gouv.fr/peren/2025-paname/paname/-/blob/sprintv2/examples/cookbook/3.mia_torchclassifier_w_shadow_models.ipynb?ref_type=heads>`_.
* **Connect your own model:** `custom model notebook <https://code.peren.gouv.fr/peren/2025-paname/paname/-/blob/sprintv2/examples/cookbook/4.mia_w_custom_wrapper.ipynb?ref_type=heads>`_.
* **Understand the ideas first:** :doc:`theory`.

The links open the notebooks on GitLab. To run them, clone the repository
and open the ``.ipynb`` files in Jupyter after installing PANAME. Use cases are Python examples combining a model, its data
and the way inputs are prepared. Adapt them to your own model and data.
See :doc:`quickstart` for running a registered example.

For a membership audit, you will eventually need examples known to have been
used for training and examples known not to have been used. Example results
alone do not establish whether your own model leaks training data.
