# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Miscellaneous functions."""

import numpy as np


MIAScore = np.ndarray


def resampling_indices_strict_half(n_models: int, n_pop: int, seed: int = 0) -> list[list[int]]:
    """Resample so that each sample is in exactly half of the shadow model training sets.

    .. note::
        **Reference:**
        Zarifzadeh, S., Liu, R., & Shokri, R. (2023).
        *Low-Cost High-Power Membership Inference Attacks*.
        `arXiv:2303.17563 <https://arxiv.org/abs/2303.17563>`_

    Parameters
    ----------
    n_models : int
        Number of shadow models to train (must be even).
    n_pop : int
        Number of samples in the entire population.
    seed : int, default=0
        Random seed used for sampling.

    Returns
    -------
    shadow_indices_list : list
        List of shadow model training sets, where each training set is a list
        of indices corresponding to samples from the entire population.
    """

    rng = np.random.default_rng(seed)

    if n_models % 2 != 0:
        raise ValueError("n_models must be even for balanced sample-wise shadow models attributions.")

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
    """Convert a list of indices to a boolean mask.

    Parameters
    ----------
    indices : list
        List of indices to convert.
    size : int
        Number of elements in the indexed array.

    Returns
    -------
    mask : list
        Boolean mask (``mask[i]`` is ``True`` if ``i`` is in ``indices`` and ``False``
        otherwise).
    """
    mask = np.zeros(size, dtype=bool)
    mask[indices] = True
    return mask.tolist()
