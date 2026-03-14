# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

import numpy as np


def format_shadow_signals(signals: np.ndarray) -> np.ndarray:
    """
    Default formatting for shadow pool signals, when using attack models (binary classifiers).
    Flatten (n_models, n_samples, *features) to 2D (n_models * n_samples, features_flat).
    """
    n_models, n_samples = signals.shape[0], signals.shape[1]
    return signals.reshape(n_models * n_samples, -1)


def format_target_signals(signals: np.ndarray) -> np.ndarray:
    """
    Default formatting for target batch signals.
    Flatten (batch_size, *features) to 2D (batch_size, features_flat).
    """
    batch_size = signals.shape[0]
    return signals.reshape(batch_size, -1)
