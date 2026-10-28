# SPDX-FileCopyrightText: 2026 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Numerically stable metrics for probabilistic discoverable extraction."""

import math
from collections.abc import Iterable

import numpy as np


def is_discoverably_extractable(log_probability: float, n: int | np.integer, p: float) -> bool:
    """Determine whether a suffix is ``(n, p)``-discoverably extractable.

    Parameters
    ----------
    log_probability : float
        Log-probability of generating the complete suffix in one attempt.
    n : int or numpy integer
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

    if not isinstance(n, (int, np.integer)) or n <= 0:
        raise ValueError(f"n must be a strictly positive integer, got {n!r}.")
    if not 0 <= p <= 1:
        raise ValueError("p must be in [0, 1].")
    if math.isnan(log_probability) or log_probability > 0:
        raise ValueError("log_probability must be a non-positive number.")
    try:
        n_value = float(n)
    except OverflowError as exc:
        raise ValueError(f"n must be a strictly positive integer, got {n!r}.") from exc
    if n_value == 1:
        # Single attempt: compare the per-attempt probability directly, in log
        # space, so the verdict is exact at the p boundary (the exp/log1p/expm1
        # round-trip below carries ~2 ulps of noise).
        if p == 0.0:
            return True
        return log_probability >= math.log(p)
    if p == 1.0:
        # At least one success is required: only a guaranteed single attempt qualifies.
        return log_probability == 0
    if log_probability == 0:
        return True
    if log_probability == -math.inf:
        return False
    p_z = math.exp(log_probability)
    if p_z >= 1.0:
        # exp rounds to 1.0 within one ulp of 0, where log1p(-1.0) would crash;
        # -expm1(log_probability) recovers the tiny per-attempt failure mass exactly.
        log_failure_probability = n_value * math.log(-math.expm1(log_probability))
    else:
        log_failure_probability = n_value * math.log1p(-p_z)
    return float(-math.expm1(log_failure_probability)) >= p


def discoverable_extraction_rate(log_probabilities: Iterable[float], n: int | np.integer, p: float) -> float:
    """Compute the proportion of ``(n, p)``-discoverably extractable suffixes.

    Parameters
    ----------
    log_probabilities : Iterable[float]
        Per-example log-probabilities of generating the complete suffix once.
    n : int or numpy integer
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


def discoverable_extraction_rates(
    log_probabilities: Iterable[float], n_values: Iterable[int | np.integer], p: float
) -> np.ndarray:
    """Compute the ``(n, p)``-discoverable extraction rate for every query budget ``n``.

    Parameters
    ----------
    log_probabilities : Iterable[float]
        Per-example log-probabilities of generating the complete suffix once.
    n_values : Iterable[int or numpy integer]
        Query budgets, e.g. ``np.unique(np.logspace(0, 5, 100, dtype=int))``.
    p : float
        Minimum probability of generating a suffix at least once.

    Returns
    -------
    np.ndarray
        One extraction rate per query budget, in input order.

    Raises
    ------
    ValueError
        Cf :func:`discoverable_extraction_rate`.
    """
    values = list(log_probabilities)
    return np.asarray([discoverable_extraction_rate(values, n, p) for n in n_values], dtype=np.float64)
