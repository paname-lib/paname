# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

import numpy as np


MIAScore = np.ndarray


def calibrate_mia_threshold(mia_scores_nonmembers: MIAScore, fpr: float = 0.01) -> float:
    """Computes the decision threshold on mia_scores based on a specific False Positive Rate (FPR)."""

    # Ensure not empty
    if not len(mia_scores_nonmembers):
        raise ValueError("mia scores for threshold calibration should not be empty.")

    # TODO default quantile method uses interpolation, we set it to higher for strict fpr guarantee
    threshold = float(np.quantile(mia_scores_nonmembers, q=1 - fpr, method="higher"))

    return threshold
