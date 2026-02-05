# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

import numpy as np


MIAScore = np.ndarray


def resampling_indices_strict_half(n_models: int, n_pop: int, seed: int = 0) -> list[list[int]]:
    """Resample so that each sample is in exactly half of the shadow model training set."""

    rng = np.random.default_rng(seed)

    half_k = n_models // 2

    # Resampling
    shadow_indices_list = [[] for _ in range(n_models)]

    # Iterate over every sample in the population
    for sample_idx in range(n_pop):
        # Select exactly K/2 random models for this sample
        chosen_models = rng.choice(n_models, size=half_k, replace=False)
        # Register this sample to the chosen models
        for model_idx in chosen_models:
            shadow_indices_list[model_idx].append(sample_idx)

    return shadow_indices_list


def indices_to_mask(indices: list[int], size: int) -> list[bool]:
    """Convert a list of indices to a boolean mask."""
    mask = np.zeros(size, dtype=bool)
    mask[indices] = True
    return mask.tolist()
