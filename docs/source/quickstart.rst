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
--------

Step-by-step notebooks — loading data, training models, running an audit,
building custom wrappers and running reconstruction — are gathered in the
:doc:`examples <examples/index>` section of this documentation.

These examples are the built notebooks present in the ``examples/cookbook/``
directory; feel free to open and run them instead of reading them. A few extra,
non-tutorial scripts and notebooks live in ``examples/others/``.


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
