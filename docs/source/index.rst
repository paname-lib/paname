..
   SPDX-FileCopyrightText: 2026 PANAME Consortium (ANSSI, CNIL, Inria and PEReN)
..
   SPDX-License-Identifier: MIT

.. PANAME documentation master file, created by
   sphinx-quickstart on Wed Feb 25 10:34:10 2026.
   You can adapt this file completely to your liking, but it should at least
   contain the root `toctree` directive.

PANAME documentation
====================

.. raw:: html

   <p align="center">
     <img class="only-light" src="_static/paname-logo-light.svg" alt="PANAME logo" width="500"/>
     <img class="only-dark" src="_static/paname-logo-dark.svg" alt="PANAME logo" width="500"/>
   </p>

PANAME aims at facilitating conformity assessment of AI models to GDPR, by aggregating and standardizing data extraction techniques.
To this end the library is meant to

* define and implement abstractions for the different data extraction techniques
* facilitate running extraction technique on production AI models at lower cost
* allow contribution and standardization of new extraction technique from the academic community

In practice, extraction techniques are segmented in 2 types :

* **Membership Inference Attacks (MIA)**: guess if a sample was present in the training data (binary classification).
* **Reconstruction Attacks (RA)**: reconstruct training samples.

.. note::

   **Attribute Inference Attacks**, which infer information about a potentially sensitive data column, are not yet implemented in the library.

These extraction techniques require more or less priors and access on training data and the AI model, denoted as the Threat Model.
Performance of extraction techniques may vary depending on the Threat Model, which may help orient defense mechanisms in ai systems.

New to PANAME? Start with :doc:`installation`, then follow the notebooks and
examples in :doc:`quickstart`.
If you already have a model and a use case in mind, use the
:doc:`guide to using PANAME on your use case <find_your_start>` to explore
suitable techniques and connect your model.

.. toctree::
   :maxdepth: 1
   :caption: Getting started

   installation
   quickstart
   find_your_start
   logging
   reproducibility
   theory
   adding_attack

.. toctree::
   :maxdepth: 1
   :caption: Paname objects

   objects/data.rst
   objects/model_wrapper.rst
   objects/extraction_techniques
   objects/signal_extractor.rst
   objects/reporting.rst

.. toctree::
   :maxdepth: 3
   :titlesonly:
   :caption: Examples

   examples/cookbook/index
   examples/others/index

.. toctree::
   :maxdepth: 3
   :caption: API reference

   api
