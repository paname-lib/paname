..
   SPDX-FileCopyrightText: 2026 PANAME Consortium (ANSSI, CNIL, Inria and PEReN)
..
   SPDX-License-Identifier: MIT

.. PANAME documentation master file, created by
   sphinx-quickstart on Wed Feb 25 10:34:10 2026.
   You can adapt this file completely to your liking, but it should at least
   contain the root `toctree` directive.

.. raw:: html

   <p align="center">
     <img class="only-light" src="_static/paname-logo-light.svg" alt="PANAME logo" width="500"/>
     <img class="only-dark" src="_static/paname-logo-dark.svg" alt="PANAME logo" width="500"/>
   </p>

PANAME aims at facilitating the evaluation of AI models' memorization of their
training data, by aggregating and standardizing data extraction techniques.
This standardization will help researchers investigate new methods and unify
reporting on them. For data controllers, this evaluation can be mandatory in certain situations under
`personal data protection laws such as
GDPR <https://www.edpb.europa.eu/documents/opinion-of-the-board-art-64/opinion-282024-on-certain-data-protection-aspects-related-to_en>`_. PANAME aims to help them implementing some of these techniques at a lower cost.

To these ends the library is meant to

* define and implement abstractions for the different data extraction techniques
* facilitate running extraction technique on production AI models at lower cost
* allow contribution and standardization of new extraction technique from the academic community

.. important::

   PANAME is a technical decision-making tool that aims to help assess whether AI models memorize personal data.
   Neither PANAME itself, nor its use cases, nor any output it generates (including audit reports and scores)
   constitute a legal opinion, an endorsement, or a certification of compliance with the GDPR or any other legal
   obligation. In particular, no output of PANAME is issued or validated by the PANAME Consortium (ANSSI, CNIL,
   Inria and PEReN) or by any of its members. PANAME is provided "as is" under the MIT license; the user remains
   solely responsible for the interpretation and use of its outputs. Using PANAME cannot, by itself, demonstrate
   compliance with applicable data-protection regulations (in particular the GDPR); such an assessment requires a
   case-by-case analysis by a data controller with its supporting documentation.

.. admonition:: Citation
   :class: note

Please add citations to the following paper if you use Paname in a scientific project :

    Couronné, R., Berkouk, N., Marion, B., Rojas Balderrama, J., Bellet, A., Boutet, A., Bordes, P., Cebere, T., Charbonnier, N., Dagréou, M., Darricau, T., Dashyan, G., Darous, R., Defréville, G., Eichler, C., Gorelick, M., Larroche, C., Magnana, L., Mania, H., Maouche, M., Brachemi Meftah, H., Pichon, C., Seimandi, T., & Serrano, L. (2026). *PANAME: An Open-Source Library for Evaluating the Privacy of AI Models*. arXiv:2612.07943. https://arxiv.org/abs/2612.07943

`Bibtex entry <https://github.com/paname-lib/paname/blob/main/CITATION.bib>`__ ::

    @misc{paname_paper,
          title={PANAME: An Open-Source Library for Evaluating the Privacy of AI Models}, 
          author={Raphaël Couronné and Nicolas Berkouk and Benoît Marion and Javier Rojas Balderrama and Aurélien Bellet and Antoine Boutet and Patrick Bordes and Tudor Cebere and Nicolas Charbonnier and Mathieu Dagréou and Thomas Darricau and Gohar Dashyan and Romain Darous and Gaspard Defréville and Cédric Eichler and Micha Gorelick and Corentin Larroche and Lucas Magnana and Hugo Mania and Mohamed Maouche and Hanene Brachemi Meftah and César Pichon and Tom Seimandi and Lucas Serrano},
          year={2026},
          eprint={2612.07943},
          archivePrefix={arXiv},
          primaryClass={cs.CR},
          url={https://arxiv.org/abs/2612.07943}, 
    }


Extraction techniques
---------------------

In practice, extraction techniques are segmented in 2 types:

* **Membership Inference Attacks (MIA)**: guess if a sample was present in the training data (binary classification).
* **Reconstruction Attacks (RA)**: reconstruct training samples.

.. note::

   **Attribute Inference Attacks**, which infer information about a potentially sensitive data column, are not yet implemented in the library.

These extraction techniques require more or less priors and access on training data and the AI model, denoted as the Threat Model.
Performance of extraction techniques may vary depending on the Threat Model, which may help orient defense mechanisms in ai systems.

Context
-------

According to `EDPB Opinion 28/2024 of 17/12/2024 <https://www.edpb.europa.eu/our-work-tools/our-documents/opinion-board-art-64/opinion-282024-certain-data-protection-aspects_en>`_ and `the CNIL's practical guidance sheets <https://www.cnil.fr/fr/ia-analyser-le-statut-dun-modele-dia-au-regard-du-rgpd>`_:

*   AI models trained on personal data cannot, in all cases, be considered anonymous.
*   In most cases, an assessment must be carried out if the controller wishes to conclude that its model is anonymous.
*   In practice, this assessment must take into account the means reasonably likely to be used to re-identify personal data, which may include extraction techniques such as:

    *   Membership Inference Attacks;
    *   Attribute Inference Attacks;
    *   Reconstruction Attacks.
*   The level of testing to consider may depend on the context in which the AI model is developed and deployed.

----

Where to start
--------------

New to PANAME? Start with :doc:`installation`, then follow the
:doc:`step-by-step examples <examples/index>`.
If you already have a model and a use case in mind, use the
:doc:`find_your_start` questionnaire to find suitable techniques and connect
your model.

The source code, issue tracker, and contribution guidelines are available on the
`PANAME GitHub repository <https://github.com/paname-lib/paname>`_.


.. toctree::
   :hidden:
   :maxdepth: 1
   :caption: Getting started

   installation
   quickstart
   find_your_start
   theory
   contributors
   contact

.. toctree::
   :hidden:
   :maxdepth: 1
   :caption: Core concepts

   objects/data.rst
   objects/model_wrapper.rst
   objects/extraction_techniques
   objects/signal_extractor.rst
   objects/reporting.rst

.. toctree::
   :hidden:
   :maxdepth: 1
   :caption: Examples

   examples/index

.. toctree::
   :hidden:
   :maxdepth: 1
   :caption: Advanced topics

   examples/5.mia_evaluation_dataset_best_practices
   adding_attack

.. toctree::
   :hidden:
   :maxdepth: 1
   :caption: API reference

   api

.. toctree::
   :hidden:
   :maxdepth: 1
   :caption: Other information

   contact
   legal_notice
   changelog
