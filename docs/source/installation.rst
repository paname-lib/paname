..
   SPDX-FileCopyrightText: 2026 PANAME Consortium (ANSSI, CNIL, Inria and PEReN)
..
   SPDX-License-Identifier: MIT

Installation
============

Install with PyPI
-----------------

You can install the most recent release from `PyPI <https://pypi.org/project/paname/>`_:

.. code-block:: bash

   pip install paname               # base
   pip install 'paname[onnx-cpu]'   # ONNX support
   pip install 'paname[diffusion]'  # diffusion attacks
   pip install 'paname[gguf-llm]'   # GGUF models via llama.cpp

Install from source
-------------------

Clone the repository and navigate to the project directory:

.. code-block:: bash

   git clone https://github.com/paname-lib/paname.git
   cd paname

Install project dependencies using the project and dependency management tool ``uv`` (v0.13.4):

.. code-block:: bash

   uv sync

Building the documentation also requires `Pandoc <https://pandoc.org/installing.html>`_
to render notebooks.

To install development dependencies (linting, tests, docs), add:

.. code-block:: bash

   uv sync --dev --group docs

After sync, run the source development tests:

.. code-block:: bash

   uv run poe test-fast  # exclude tests depending on Hugging Face
   uv run poe test-all   # execute all test, only available with CUDA

Special cases for source installations
--------------------------------------

To work with ONNX models:

.. code-block:: bash

   uv sync --extra onnx-cpu  # CPU inference
   uv sync --extra onnx-gpu  # GPU inference (Linux/Windows only)

To work with diffusion use-cases, sync the library with the ``--extra diffusion`` option:

.. code-block:: bash

   uv sync --extra diffusion

To work with LLM inference engines you have four configurations:

1. ``transformers`` (based on ``torch``), installed by default.
2. APIs OpenAI-compatible, installed by default.
3. GGUF models via ``llama.cpp``: install it manually with the option ``--extra gguf-llm``
   (to install a GPU-enabled build of ``llama.cpp``, use the build flag ``CMAKE_ARGS="-DGGML_CUDA=ON"``).
4. Offline inference models via vLLM, available only on GPU. Install it manually along
   with the option ``--extra vllm-llm``.

Development with containers
---------------------------

To reproduce the development environment using containers, there
is a Dockerfile available based on Python 3.11 with uv 0.13.4. Alternatively, use ``podman``.

.. code-block:: bash

   docker build -t paname .
   docker container run -it --rm paname:latest

Then inside the container, install the library as usual. For example:

.. code-block:: bash

   uv sync --dev --group docs
