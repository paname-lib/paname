# SPDX-FileCopyrightText: 2026 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Numerically stable ``(n, p)``-discoverable extraction metrics."""

import numpy as np
import numpy.typing as npt


def extraction_probability(suffix_log_probs: npt.ArrayLike, n: float) -> npt.NDArray[np.floating]:
    r"""Probability of generating each suffix at least once in ``n`` independent attempts.

    .. math::
        1 - (1 - p_z)^n = -\operatorname{expm1}\left(n \cdot \operatorname{log1p}(-e^{\log p_z})\right)

    Parameters
    ----------
    suffix_log_probs : array-like
        Log-probability :math:`\log p_z` of generating each complete suffix in one attempt.
        NaN entries (unscored samples) propagate as NaN.
    n : float
        Number of independent generation attempts.

    Returns
    -------
    npt.NDArray[np.floating]
        Per-sample probability of at least one successful extraction.

    Raises
    ------
    ValueError
        If ``n`` is not strictly positive or a log-probability is positive.
    """
    if n <= 0:
        raise ValueError(f"n must be strictly positive, got {n}.")
    log_pz = np.asarray(suffix_log_probs, dtype=np.float64)
    if np.any(log_pz > 0):
        raise ValueError("Log-probabilities must be non-positive.")

    # log1p(-1) = -inf yields a probability of exactly 1, and exp(-inf) = 0 a probability of 0
    with np.errstate(divide="ignore"):
        log_failure_probability = n * np.log1p(-np.exp(log_pz))
    return -np.expm1(log_failure_probability)


def extraction_rate(suffix_log_probs: npt.ArrayLike, n: float, p: float) -> float:
    """Fraction of samples that are ``(n, p)``-discoverably extractable.

    A sample is ``(n, p)``-discoverably extractable when the probability of generating its suffix at least
    once in ``n`` attempts is at least ``p``.

    Parameters
    ----------
    suffix_log_probs : array-like
        Log-probability of generating each complete suffix in one attempt. NaN entries are ignored.
    n : float
        Number of independent generation attempts.
    p : float
        Minimum probability of generating the suffix at least once, in ``[0, 1]``.

    Returns
    -------
    float
        Fraction of (non-NaN) samples that are ``(n, p)``-discoverably extractable.

    Raises
    ------
    ValueError
        If ``p`` is outside ``[0, 1]`` or no sample was scored.
    """
    if not 0 <= p <= 1:
        raise ValueError(f"p must be in [0, 1], got {p}.")
    probabilities = extraction_probability(suffix_log_probs, n)
    probabilities = probabilities[~np.isnan(probabilities)]
    if probabilities.size == 0:
        raise ValueError("At least one scored sample is required.")
    return float(np.mean(probabilities >= p))
