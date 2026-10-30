..
   SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
..
   SPDX-License-Identifier: LicenseRef-PanameLicense

Installation
============

Clone the repository and navigate to the project directory:

.. code-block:: bash

   git clone https://code.peren.gouv.fr/peren/2025-paname/paname.git
   cd paname

PANAME uses specific libraries depending the targeted hardware. You must install an
appropiated group among the following with the project manager and dependencies management
tool ``uv`` (v0.13.4):

.. code-block:: bash

   uv sync --group cpu    # on x86_64
   uv sync --group mac    # on macOS
   uv sync --group cu126  # with CUDA 12 (on x86_64)
   uv sync --group cu130  # with CUDA 13 (on x86_64)

After sync, check the installation:

.. code-block:: bash

   uv run poe test       # execute most of test, adapted for CPU
   uv run poe test-fast  # exclude tests depending on Huffing Face
   uv run poe test-all   # execute all test, only available with CUDA

Special cases
-------------

To work with diffusion use-cases, you have to sync the library as follows:

.. code-block:: bash

   uv sync --group <cpu | mac | cu126 | cu130> --extra diffusion

To work with LLM inference engines you have four configurations:

1. ``transformers`` (based on ``torch``, installed by default.
2. APIs OpenAI-compatible, installed by default.
3. GGUF models via ``llama.cpp``, available only on GPU. Install it manually along with
   the option ``--extra gguf-llm``. In order to properly install ``llama.cpp`` use the
   the `build_flag` ``CMAKE_ARGS="-DGGML_CUDA=ON``.
4. Offline inference models via vLLM, available only on GPU. Install it manually along
   with the opetion ``--extra vllm-llm``.

Development with containers
---------------------------

To reprodue the development environment using containers (used in the CI at PEReN), there
is a Dockerfile available based on Python 3.11 with uv 0.13.4. Alternatively, use ``podman``
by setting ``alias docker=podman``.

.. code-block:: bash

   docker build -t paname .
   docker container run -it --rm paname:latest

Then inside the container, install the library as usual. For example:

.. code-block:: bash

   uv sync --group cpu --dev --group docs
