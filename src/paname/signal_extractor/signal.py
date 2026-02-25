# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

"""Helper functions for signal extraction."""

from collections.abc import Callable
from typing import Any, Literal, TypeVar, get_args

import numpy as np

from paname.signal_extractor.base import LogitsEstimator, LossEstimator


BatchT = TypeVar("BatchT")
SignalAccessFn = Callable[[Any, BatchT], np.ndarray]
SignalType = Literal[
    "Loss", "Logits"
]  # TODO Literal for now, to type ? (e.g. for more complicated gradient/activations)


def signal_access_factory(signal_type: SignalType) -> SignalAccessFn:
    """Returns a function extracting the desired signal from a model for a batch of inputs.
    The function takes two arguments (the model and the batch) and returns the signal.

    Parameters
    ----------
    signal_type : {'Loss', 'Logits'}
        Name of the signal to extract.

    Returns
    -------
    signal_access_function : callable
        Signal-extracting function.
    """
    match signal_type:
        case "Logits":

            def _default_logits_signal(model: LogitsEstimator, batch: Any) -> np.ndarray:
                """Default signal function: extracts logits from model."""
                return model.get_logits(batch)

            return _default_logits_signal
        case "Loss":

            def _default_loss_signal(model: LossEstimator, batch: Any) -> np.ndarray:
                """Default signal function: extracts loss from model."""
                return model.get_loss(batch)

            return _default_loss_signal
        case _:
            raise ValueError(f"Signal type should be one of {get_args(SignalType)}. Got {signal_type} instead.")
