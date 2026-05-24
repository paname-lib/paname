# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Signal-formatting helpers for attack-model based MIAs (Shokri et al. 2017).

LiRA- and RMIA-specific helpers (rescale_logits, gaussian distribution
estimation, get_confidences, etc.) used to live here but have moved into the
strategies that own them:
:mod:`paname.extraction_techniques.mia.gaussian_calibration` and
:mod:`paname.extraction_techniques.mia.ratio_calibration`.
"""

import numpy as np


def format_shadow_signals(signals: np.ndarray) -> np.ndarray:
    """Flatten shadow pool signals for attack models (binary classifiers).

    Parameters
    ----------
    signals : np.ndarray
        Shadow model signals. Shape: ``(n_models, n_samples, *features)``.

    Returns
    -------
    np.ndarray
        Flattened signals. Shape: ``(n_models * n_samples, features_flat)``.
    """
    n_models, n_samples = signals.shape[0], signals.shape[1]
    return signals.reshape(n_models * n_samples, -1)


def format_target_signals(signals: np.ndarray) -> np.ndarray:
    """Flatten target batch signals.

    Parameters
    ----------
    signals : np.ndarray
        Target model signals. Shape: ``(batch_size, *features)``.

    Returns
    -------
    np.ndarray
        Flattened signals. Shape: ``(batch_size, features_flat)``.
    """
    batch_size = signals.shape[0]
    return signals.reshape(batch_size, -1)
