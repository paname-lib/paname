# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

import logging

import pytest


LOGGERS_TO_SUPPRESS = [
    "httpcore",
    "httpx",
    "fsspec",
    "urllib3",
    "requests",
    "filelock",
    "matplotlib",
    "onnxscript",
    "onnx_ir",
    "transformers",
    "datasets",
    "PIL",
]


@pytest.fixture(autouse=True, scope="session")
def disable_third_party_logging():
    for logger_name in LOGGERS_TO_SUPPRESS:
        logging.getLogger(logger_name).setLevel(logging.WARNING)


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
