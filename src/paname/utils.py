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



def resampling_strict_half(n_models, n_pop):
    """ Resample so that each sample is in exactly half of the shadow model training set."""
    
    half_k = n_models // 2

    # Resampling
    shadow_indices_list = [[] for _ in range(n_models)]

    # 2. Iterate over every sample in the population
    for sample_idx in range(n_pop):
        # Select exactly K/2 random models for this sample
        chosen_models = np.random.choice(n_models, size=half_k, replace=False)
        # Register this sample to the chosen models
        for model_idx in chosen_models:
            shadow_indices_list[model_idx].append(sample_idx)
            
    return shadow_indices_list