# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Example: creates a PANAME report using a sythetic dataset containing 1 billion samples.

This script shows the scalability of the report generation.
"""

# pylint: disable=all

from datetime import datetime

import numpy as np

from paname.config import _OUTPUT_PATH
from paname.metrics.mia import MIAResult
from paname.reporting import generate_mia_report


RANDOM_STATE = 42
N_SAMPLES = 1_000_000_000


def main() -> None:

    print(f"{datetime.now()}: Generating data...")

    # Simulation of an attack scoring 1B samples
    mia_scores = np.random.rand(N_SAMPLES)

    # Half of the synthetic data are IN samples, the oter half are OUT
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
