# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Simple numpy helpers"""

import numpy as np


def list_to_numpy_w_padding(arrays: list[list[float]] | list[np.ndarray], pad_value: float = np.nan) -> np.ndarray:
    """
    Convert a list of 1D NumPy arrays of varying lengths into a
    2D padded NumPy array with padding to a specific value

    Parameters
    ----------
    arrays : list[np.ndarray]
        A list of 1D NumPy arrays with dtype convertible to float.
        Arrays may have different lengths.
    pad_value : float, optional
        The value used to pad shorter arrays (default is np.nan).

    Returns
    -------
    np.ndarray
        A 2D NumPy array of shape (n_arrays, max_length) with dtype float64,
        where `max_length` is the length of the longest input array.
    """
    arrays = [np.asarray(a, dtype=np.float64) for a in arrays]

    lengths = [len(a) for a in arrays]
    max_len = max(lengths)

    padded = np.full((len(arrays), max_len), pad_value, dtype=np.float64)

    mask = np.arange(max_len) < np.array(lengths)[:, None]
    padded[mask] = np.concatenate(arrays)

    return padded
