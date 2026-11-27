..
   SPDX-FileCopyrightText: 2026 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
..
   SPDX-License-Identifier: LicenseRef-PanameLicense

Guide to using PANAME on your use case
=====================================

Already have a model and a use case in mind? Describe your task, model access
and available resources to find suitable extraction techniques and examples
to adapt to your own model and data. You can always choose **I don't know**.

If you are new to PANAME, begin with :doc:`installation` and :doc:`quickstart`
to learn the library through a worked example, then return to this guide
when you are ready to apply it to your own use case.

No model is loaded, no audit is run, and your answers stay in this page.
Your task and tool select a wrapper whose implemented signals constrain the
suggested techniques.

.. paname-guidance::

.. raw:: html

   <noscript><p>The interactive guide needs JavaScript. You can use the starting points below instead.</p></noscript>

Prefer to browse?
-----------------

* **Try a text model:** `language model notebook <https://code.peren.gouv.fr/peren/2025-paname/paname/-/blob/sprintv2/examples/cookbook/quickstart/1.mias_clm.ipynb?ref_type=heads>`_.
* **Try an image classifier:** `classifier notebook <https://code.peren.gouv.fr/peren/2025-paname/paname/-/blob/sprintv2/examples/cookbook/quickstart/2.mia_torchclassifier_w_shadow_models.ipynb?ref_type=heads>`_.
* **Connect your own model:** `custom model notebook <https://code.peren.gouv.fr/peren/2025-paname/paname/-/blob/sprintv2/examples/cookbook/quickstart/3.custom_model.ipynb?ref_type=heads>`_.
* **Understand the ideas first:** :doc:`theory`.

The links open the notebooks on GitLab. To run them, clone the repository
and open the ``.ipynb`` files in Jupyter after installing PANAME. Use cases are Python examples combining a model, its data
and the way inputs are prepared. Adapt them to your own model and data.
See :doc:`quickstart` for running a registered example.

For a membership audit, you will eventually need examples known to have been
used for training and examples known not to have been used. Example results
alone do not establish whether your own model leaks training data.
