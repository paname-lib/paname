..
   SPDX-FileCopyrightText: 2026 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
..
   SPDX-License-Identifier: LicenseRef-PanameLicense

Preview the documentation
=========================

Build from the repository root, using the project's existing environment
with the docs group installed and a local LaTeX installation (see
``docs/questionnaire/README.rst``):

.. code-block:: bash

   uv run --no-sync poe docs
   uv run --no-sync python -m http.server 8765 --bind 127.0.0.1 --directory docs/build/html

The questionnaire is at ``http://127.0.0.1:8765/find_your_start.html``.
It runs entirely in the browser: neither a model nor CUDA nor a running
Jupyter kernel is required. Rebuild the docs after changing their sources.

View from Windows when the code is on a remote machine
------------------------------------------------------

Keep the HTTP server above running on the remote machine. In Windows
PowerShell, use the same SSH destination that you normally use to connect:

.. code-block:: powershell

   ssh -N -L 8765:127.0.0.1:8765 USER@GPU_HOST

Keep that terminal open and visit
``http://127.0.0.1:8765/find_your_start.html`` in your Windows browser.
The server listens only on the remote loopback address; the SSH tunnel
forwards it to your Windows machine. If port 8765 is already occupied on
Windows, use ``-L 8766:127.0.0.1:8765`` and open port 8766 instead.

For VS Code Remote SSH, forwarding remote port 8765 in the **Ports** panel
is an alternative to the PowerShell command.

Offline preview
---------------

Copy the entire ``docs/build/html`` directory to Windows and open
``find_your_start.html``. Keep ``_static`` alongside it.
The questionnaire data is included in the build and works offline.
Example links open GitLab on the ``sprintv2`` branch and require internet access.

Maintain the questionnaire catalogue
------------------------------------

``docs/guidance/taxonomy.toml`` is the editable source for attacks, wrappers,
examples, questions and help text. The recommendation engine lives in
``docs/source/_static/guidance.js``. Sphinx validates the catalogue and embeds
it in the HTML; the browser needs no Python runtime or TOML parser.

To add an attack, copy an existing ``[attacks."Name"]`` entry and fill in:

* ``family``: ``"mia"`` or ``"reconstruction"``;
* ``tasks``: identifiers from ``[tasks]``;
* ``source``: the implementation path relative to the repository root;
* ``requires``: capability or resource identifiers from ``[facts]`` that must
  all be available;
* ``any_of``: groups of alternatives, for example ``[["loss", "logits"]]``.
  At least one fact in each group must be available;
* ``brief``: the short description shown in the results;
* ``configuration``: implementation-specific setup advice.

Use ``requires = []`` and ``any_of = []`` when there are no such prerequisites.
A missing or unanswered fact stays unknown; it never establishes compatibility.
These entries describe prerequisites, not expected attack performance.
Register new attacks in PANAME's CLI separately as described in ``AGENTS.md``.

To add a wrapper, append a ``[[wrappers]]`` entry with its ``name``, ``backend``,
``tasks``, ``file`` (relative to ``src/paname/signal_extraction/model_wrappers/``)
and ``outputs`` (a user-facing explanation including any limitations).
The questionnaire matches wrappers by task and backend; a wrapper card does
not automatically answer the capability questions for the user. When multiple
wrappers match, the first entry is shown.

If an attack needs a new capability, add a ``[facts.identifier]`` entry with
``label``, ``help``, ``group`` (``"signals"`` or ``"resources"``), and ``related``
(a list of extra questions to show alongside it, usually ``[]``).
New tasks also need an entry in ``[taskLabels]``. New examples use
``[[examples]]`` with ``tasks``, ``backend``, ``path``, ``purpose`` and ``families``.

After editing the TOML, rebuild the documentation from the repository root.
Sphinx regenerates the questionnaire PDF as part of its HTML build:

.. code-block:: bash

   uv run --no-sync poe docs

The build requires the existing LaTeX tool ``pdflatex`` and generates both
``docs/questionnaire/fiches-attaques-wrappers.tex`` and its PDF. These are generated
artifacts; edit the TOML rather than the TeX. See ``docs/questionnaire/README.rst``
for prerequisites and output options. The PDF is downloadable from the
questionnaire page.

Run the catalogue validation and JavaScript behaviour checks with:

.. code-block:: bash

   uv run --no-sync pytest tests/unit/test_guidance.py

The JavaScript checks need an existing Node.js installation and are explicitly
skipped when it is unavailable. Keep the SPDX comments in new TOML or JavaScript
files; no ``REUSE.toml`` annotation is needed for these files.
