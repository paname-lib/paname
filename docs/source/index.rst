..
   SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
..
   SPDX-License-Identifier: LicenseRef-PanameLicense

.. Paname documentation master file, created by
   sphinx-quickstart on Wed Feb 25 10:34:10 2026.
   You can adapt this file completely to your liking, but it should at least
   contain the root `toctree` directive.

Paname documentation
====================

Paname aims at facilitating conformity assessment of AI models to GDPR, by aggregating and standardizing data extraction techniques.
To this end the library is meant to

* define and implement abstractions for the different data extraction techniques
* facilitate running extraction technique on production AI models at lower cost
* allow contribution and standardization of new extraction technique from the academic community

In practice, extraction techniques are segmented in 3 types :

* **Membership Inference Attacks (MIA)**: guess if a sample was present in the training data (binary classification).
* **Attribute Inference Attacks (AIA)**: infer an attribute via an access to the model.
* **Reconstruction Attacks (RA)**: reconstruct training samples.

These extraction techniques require more or less priors and access on training data and the AI model, denoted as the Threat Model.
Performance of extraction techniques may vary depending on the Threat Model, which may help orient defense mechanisms in ai systems.

.. toctree::
   :maxdepth: 1
   :caption: Getting started

   installation
   quickstart
   logging
   reproducibility
   theory
   adding_attack

.. toctree::
   :maxdepth: 3
   :caption: API reference

   api
