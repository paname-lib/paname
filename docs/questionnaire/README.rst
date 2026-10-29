..
   SPDX-FileCopyrightText: 2026 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
..
   SPDX-License-Identifier: LicenseRef-PanameLicense

Questionnaire reference PDF
===========================

The web questionnaire and this PDF share one editable source:
``docs/guidance/taxonomy.toml``. Questions, explanations, attack prerequisites
(including OR groups), wrappers and examples are all read from that catalogue.
Do not edit ``fiches-attaques-wrappers.tex`` directly: it is generated along
with ``fiches-attaques-wrappers.pdf``.

From the repository root, using the existing environment:

.. code-block:: bash

   uv run --no-sync poe docs

The Sphinx HTML build generates this PDF automatically before reading the
documentation sources, including when using ``make html`` or ``sphinx-build``
directly. It validates the catalogue, renders LaTeX and runs ``pdflatex`` twice
in a temporary directory. It replaces the generated TeX and PDF only after
compilation succeeds. Additional entries paginate automatically.

PDF generation needs a local LaTeX installation providing ``pdflatex``,
``lmodern``, ``geometry``, ``needspace`` and ``hyperref``. There are no additional
Python dependencies, model downloads or network requests. The LaTeX installation
is needed by ``poe docs`` because it regenerates the PDF. The catalogue and
recommendation tests do not require LaTeX.

To preview changes without replacing the committed artifacts:

.. code-block:: bash

   uv run --no-sync python -m docs.questionnaire.generate --output-directory /tmp/paname-questionnaire

``--catalogue PATH`` selects another TOML file for a preview. The generator is
``docs/questionnaire/generate.py``; it handles formatting, not recommendation
scoring. Review scientific accuracy against the attack and wrapper
implementations when changing the catalogue.
