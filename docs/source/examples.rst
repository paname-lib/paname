..
   SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
..
   SPDX-License-Identifier: change-licence-headers-from-mit-to-custom-paname

Examples
========

Offline shadow-model integration
--------------------------------

PANAME's registered use cases are benchmark-style configurations exposed
through the CLI registry. Some workflows are better presented as examples
instead of first-class ``PanameUseCase`` objects.

The offline shadow-model workflow is one of them:

* the target model is trained outside the registry
* shadow models are trained and persisted by the user
* PANAME is configured afterward with dataset, loader, and wrapper adapters

See the example script here:

* ``examples/shadow_model_training_offline.py``
