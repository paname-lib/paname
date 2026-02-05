# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Generic, Iterable, TypeVar

import numpy as np

from paname.attacks.mia.utils.abstract_shadow_model_pool import (
    AbstractShadowModelPool,
    Signal,
)
from paname.signal_extractor.signal import SignalType, signal_access_factory


LocalModelT = TypeVar("LocalModelT")
WrappedModelT = TypeVar("WrappedModelT")
BatchT = TypeVar("BatchT")


@dataclass
class LocalModelShadowModelPool(AbstractShadowModelPool, Generic[LocalModelT, WrappedModelT]):
    """
    Instantiation of ShadowModelPool in the case of "IntermediateIntegration" to Paname. In this setup :
    - no training : the user has trained its own shadow models (own infra)
    - inference : can be performed in Paname framework.

    The user provide the trained shadow models to paname, by passing paths/loaders/signal_extractor as inputs to
    LocalModelShadowModelPool class.

    Note 1 : in the case of inference on (a part of) the population dataset Z (which happens in RMIA, LiRA,
    ShadowModelMIA), the dataset on which to perform inference is the same/a subset as the training dataset for the
    shadow models. Are there ways to check that ? If so do we want that sort of guarantees ?

    Note 2 : WARNING if the training of the shadow models was not done in the right way, MIAs will silently fail.
    """

    model_paths: list[Path]
    model_loader: Callable[[Path], LocalModelT]
    model_signal_extractor: Callable[[LocalModelT], WrappedModelT]

    def __post_init__(self):
        if len(self.model_paths) != self.n_shadow:
            raise ValueError(
                f"Incompatibility in number of shadow models. "
                f"Got {self.n_shadow} masks for {len(self.model_paths)} paths. "
            )

    def get_model_signals(self, i: int, dataloader: Iterable[BatchT], signal_type: SignalType) -> Signal:
        """Specific signal extraction in the case of local model, with inference from the model.
        #TODO for now inference is done for the whole dataset to factorize the model_loading. It could be done
        also on each batch, via caching the model used. Would this be more practical / closer to signal_extractors ?
        """

        signal_access_fn = signal_access_factory(signal_type)

        # Load model
        local_model = self.model_loader(self.model_paths[i])
        wrapped_model = self.model_signal_extractor(local_model)

        # compute mia score for each batch separately
        batch_scores = [signal_access_fn(wrapped_model, batch) for batch in dataloader]

        # Concatenate batches
        signals = np.concatenate(batch_scores)

        return signals
