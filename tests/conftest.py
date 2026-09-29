# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

import logging

import pytest


@pytest.fixture(autouse=True)
def disable_logging():
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("fsspec").setLevel(logging.WARNING)
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    logging.getLogger("requests").setLevel(logging.WARNING)
    logging.getLogger("filelock").setLevel(logging.WARNING)


@pytest.fixture(autouse=True)
def disable_onnx():
    logging.getLogger("onnxscript").setLevel(logging.WARNING)
    logging.getLogger("onnx_ir").setLevel(logging.WARNING)


@pytest.fixture(autouse=True)
def disable_huggingface():
    logging.getLogger("transformers").setLevel(logging.WARNING)
    logging.getLogger("datasets").setLevel(logging.WARNING)
    logging.getLogger("filelock").setLevel(logging.WARNING)


@pytest.fixture(autouse=True)
def suppress_pil_logs():
    logging.getLogger("PIL").setLevel(logging.WARNING)


def pytest_addoption(parser):
    parser.addoption(
        "--run-all",
        action="store_true",
        default=False,
        help="Run all tests, including manual and notebook tests.",
    )


def pytest_collection_modifyitems(config, items):
    # --run-all: run everything.
    if config.getoption("--run-all"):
        return

    # Explicit -m expression: let pytest select the tests.
    if config.getoption("-m"):
        return

    # Default: only run tests that are neither manual nor notebook.
    skip_special = pytest.mark.skip(
        reason=("manual and notebook tests are excluded by default; use -m manual, -m notebook, or --run-all")
    )

    for item in items:
        if "manual" in item.keywords or "notebook" in item.keywords:
            item.add_marker(skip_special)
