..
   SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
..
   SPDX-License-Identifier: LicenseRef-PanameLicense
   
Installation
============

.. code-block:: bash

   # Clone the repository and navigate to the project directory
   git clone https://code.peren.gouv.fr/peren/2025-paname/paname.git
   cd paname

   # Dependency installation via uv==0.9.11
   python -m venv .venv
   uv sync

   # Optional additional dependency installations:
   # --all-groups : installs CI dependencies for contributing
   # --extra gguf : installs dependencies to run GGUF models via llama.cpp
   # --extra vllm-llm : installs dependencies to run safetensors models via vLLM

   # Example: install CI and GGUF dependencies
   uv sync --all-groups --extra gguf

   # Check installation by running tests
   uv run pytest tests/

   # To run only tests that do not query Hugging Face
   uv run pytest tests/ -k "not huggingface"