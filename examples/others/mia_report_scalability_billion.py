# SPDX-FileCopyrightText: 2026 PANAME Consortium (ANSSI, CNIL, Inria and PEReN)
#
# SPDX-License-Identifier: MIT

"""Example: stress-test PANAME report generation on a synthetic 1-billion-sample audit.

This script shows the scalability of the report generation pipeline: it simulates
an extraction technique scoring a billion samples, builds a single ``MIAResult`` from those
scores, and renders a Markdown report.

How to use it:
1. Run from the repository root:
   ``uv run python examples/others/mia_report_scalability_billion.py``
2. The report (Markdown + ROC/score-distribution figures) is written to
   ``_OUTPUT_PATH`` (defined in ``paname.config``).

Memory warning: building two ``float64`` arrays of 1 billion samples plus the
resulting ``MIAResult`` requires on the order of 16-24 GB of RAM, and computing
``AUC`` on a billion points is slow. Lower ``N_SAMPLES`` (e.g. ``10**7``) to run
on a laptop — the code path is identical and still exercises report generation.
"""

# pylint: disable=all

from datetime import datetime

import numpy as np

from paname.config import _OUTPUT_PATH
from paname.metrics.mia import MIAResult
from paname.reporting import generate_mia_report


RANDOM_STATE = 42
# Number of synthetic audit samples. Lower to e.g. 10**7 if you are short on RAM.
N_SAMPLES = 1_000_000_000


def main() -> None:

    print(f"{datetime.now()}: Generating data...")

    # Simulation of an extraction technique scoring N_SAMPLES samples
    mia_scores = np.random.rand(N_SAMPLES)

    # Half of the synthetic data are IN samples, the other half are OUT
    membership_audit = np.ones(N_SAMPLES)
    membership_audit[: N_SAMPLES // 2] = 0

    print(f"{datetime.now()}: Computing results...")
    mia_result = MIAResult(membership_audit, mia_scores)

    print(f"AUC : {mia_result.metrics['AUC']}")

    print(f"{datetime.now()}: Generating report at {_OUTPUT_PATH}...")
    md_path = generate_mia_report(
        results={
            "ShadowAttackModelMIA (Logits)": mia_result,
        },
        output_dir=_OUTPUT_PATH,
        title="MIA Report — Synthetic Classification",
        generated_by="Some entity name",
        model_wrapper="test_1B",
        target_model_name="test_1B",
        random_state=RANDOM_STATE,
    )
    print(f"{datetime.now()}: Report saved at {md_path}")


if __name__ == "__main__":
    main()
