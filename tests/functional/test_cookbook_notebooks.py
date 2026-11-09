# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

import os
import subprocess
import sys

import pytest

from paname.config import PANAME_PATH


COMPATIBLE_NOTEBOOKS = [
    # NOTE: Not yet for LLMs (may be too long)
    pytest.param(
        PANAME_PATH / "examples/cookbook/quickstart/2.mia_torchclassifier_w_shadow_models.ipynb",
        marks=pytest.mark.huggingface,
    ),
    pytest.param(
        PANAME_PATH / "examples/cookbook/quickstart/4.custom_wrapper_example.ipynb",
        marks=pytest.mark.huggingface,
    ),
]


@pytest.mark.notebook
@pytest.mark.parametrize("notebook_path", COMPATIBLE_NOTEBOOKS)
def test_notebook_runs(notebook_path, tmp_path):

    # Remove coverage variables (risk of inconsistencies)
    clean_env = {k: v for k, v in os.environ.items() if not k.startswith(("COV_CORE_", "COVERAGE_"))}

    # Add your custom test environment variable (reduce compute load of notebooks to run faster)
    clean_env["PANAME_TEST_MODE"] = "1"

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "nbconvert",
            "--to",
            "notebook",
            "--execute",
            notebook_path,
            "--output-dir",
            str(tmp_path),
            "--ExecutePreprocessor.timeout=300",
        ],
        cwd=PANAME_PATH,
        env=clean_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, (
        f"Notebook {notebook_path} failed to execute.\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    )
