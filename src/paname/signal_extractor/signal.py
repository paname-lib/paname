# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

from collections.abc import Callable
from typing import Any, Literal, TypeVar, get_args

import numpy as np

from paname.signal_extractor.base import LabelEstimator, LogitsEstimator, LossEstimator


BatchT = TypeVar("BatchT")
SignalAccessFn = Callable[[Any, BatchT], np.ndarray]
SignalType = Literal[
    "Loss", "Logits", "Label"
]  # TODO Literal for now, to type ? (e.g. for more complicated gradient/activations)


def signal_access_factory(signal_type: SignalType) -> SignalAccessFn:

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
        case "Label":

            def _default_label_signal(model: LabelEstimator, batch: Any) -> np.ndarray:
                """Default signal function: extracts labels from model.
                NOTE: use for label-only MIAs ?
                """
                return model.get_labels(batch)

            return _default_label_signal
        case _:
            raise ValueError(f"Signal type should be one of {get_args(SignalType)}. Got {signal_type} instead.")
