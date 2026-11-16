# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Example: integrate PANAME with user-managed offline shadow models.

This script demonstrates an integration pattern rather than a registered
`PanameUseCase`:

- Original Use-case : the user trains a target model outside the PANAME registry
- Optional additions to improve MIA performance: the user trains and persists shadow models offline
- PANAME is then configured with interfaces for dataset loading, model loading,
  and model wrapping so a shadow-model-based MIA can run

This script serve as an exempla of when shadow model artifacts are managed by the user outside PANAME's standard
benchmark-style use cases. (Note that in-paname shadow model training is not yet supported).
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
    mia_scores = np.random.rand(N_SAMPLES)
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
