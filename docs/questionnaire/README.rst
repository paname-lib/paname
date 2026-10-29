..
   SPDX-FileCopyrightText: 2026 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
..
   SPDX-License-Identifier: LicenseRef-PanameLicense

Questionnaire reference PDF
===========================

``fiches-attaques-wrappers.tex`` is the editable source of the committed
``fiches-attaques-wrappers.pdf``. After updating the questionnaire or the
technique catalogue, update the source and regenerate the PDF with LaTeX:

.. code-block:: bash

   pdflatex -interaction=nonstopmode -halt-on-error -output-directory=docs/questionnaire docs/questionnaire/fiches-attaques-wrappers.tex

Check correspondence with the documentation questionnaire from the repository
root, using the existing development environment:

.. code-block:: bash

   uv run --no-sync pytest tests/unit/test_guidance_pdf.py

The tests check wording, explanations, question numbers, technique tasks and
mandatory/alternative prerequisites, and wrapper outputs. They use no models,
network access or documentation build. Poppler's ``pdftotext`` executable is
needed to check the actual PDF text; those checks are explicitly skipped if it
is absent, while the TeX checks still run. Use an environment with
``pdftotext`` for the full verification before publishing a regenerated PDF.

These tests detect differences between the documents. Reviewers still need to
validate scientific accuracy against each technique's implementation using
the checklist in the merge request.
