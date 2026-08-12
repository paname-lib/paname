# SPDX-FileCopyrightText: 2026 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Numerically stable metrics for probabilistic discoverable extraction."""

import math
from collections.abc import Iterable

import numpy as np


def is_discoverably_extractable(log_probability: float, n: int, p: float) -> bool:
    """Determine whether a suffix is ``(n, p)``-discoverably extractable.

    Parameters
    ----------
    log_probability : float
        Log-probability of generating the complete suffix in one attempt.
    n : int
        Number of independent generation attempts.
    p : float
        Minimum probability of generating the suffix at least once.

    Returns
    -------
    bool
        Whether the probability of at least one extraction is at least ``p``.

    Raises
    ------
    ValueError
        If ``n`` is not strictly positive, ``p`` is outside ``[0, 1]``, or
        ``log_probability`` is not a valid log-probability.
    """

    if n <= 0:
        raise ValueError("n must be a strictly positive integer.")
    if not 0 <= p <= 1:
        raise ValueError("p must be in [0, 1].")
    if math.isnan(log_probability) or log_probability > 0:
        raise ValueError("log_probability must be a non-positive number.")
    if log_probability == -math.inf:
        extraction_probability = 0.0
    elif log_probability == 0:
        extraction_probability = 1.0
    else:
        p_z = math.exp(log_probability)
        log_failure_probability = n * math.log1p(-p_z)
        extraction_probability = float(-math.expm1(log_failure_probability))

    return extraction_probability >= p


def discoverable_extraction_rate(log_probabilities: Iterable[float], n: int, p: float) -> float:
    """Compute the proportion of ``(n, p)``-discoverably extractable suffixes.

    Parameters
    ----------
    log_probabilities : Iterable[float]
        Per-example log-probabilities of generating the complete suffix once.
    n : int
        Number of independent generation attempts per example.
    p : float
        Minimum probability of generating a suffix at least once.

    Returns
    -------
    float
        Fraction of suffixes that are ``(n, p)``-discoverably extractable.

    Raises
    ------
    ValueError
        If no log-probability is provided, or if ``n``, ``p``, or a
        log-probability is invalid.
    """

    values = list(log_probabilities)
    if not values:
        raise ValueError("At least one suffix log-probability is required.")
    extractable = [is_discoverably_extractable(value, n, p) for value in values]
    return float(np.mean(extractable))
