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
from paname.signal_extractor.signal import SignalExtractor


LocalModelT = TypeVar("LocalModelT")
WrappedModelT = TypeVar("WrappedModelT")
BatchT = TypeVar("BatchT")


@dataclass
class LocalModelShadowModelPool(AbstractShadowModelPool, Generic[LocalModelT, WrappedModelT]):
    """Instantiation of ShadowModelPool for locally stored models.

    This class handles the "IntermediateIntegration" scenario where the user has
    already trained shadow models on their own infrastructure and provides
    paths and loaders to Paname.

    Parameters
    ----------

    model_paths : list of Path
        List of file paths to the saved shadow models.

    model_loader : Callable[[Path], LocalModelT]
        A function that loads a model from a given path.

    model_signal_extractor : Callable[[LocalModelT], WrappedModelT]
        A function that wraps the loaded model into a Paname-compatible estimator
        (e.g., LossEstimator, LogitsEstimator).

    resampling_details : ResamplingDetails
        Inherited from AbstractShadowModelPool. Contains the masks and
        resampling strategy used during the training of these models.

    Notes
    -----
    **On Dataset Consistency:**
    In the case of inference on (a part of) the population dataset Z (which happens
    in RMIA, LiRA, ShadowModelMIA), the dataset on which to perform inference is
    usually the same (or a subset) as the training dataset for the shadow models.
    Users must ensure consistency between the provided dataset and the one used
    to train the local models.

    **Warning:**
    If the training of the shadow models was not done correctly (e.g., respecting
    the resampling masks), MIAs will silently fail.
    Notes
    -----
    **On Dataset Consistency:**
    In the case of inference on (a part of) the population dataset Z (which happens
    in RMIA, LiRA, ShadowModelMIA), the dataset on which to perform inference is
    usually the same (or a subset) as the training dataset for the shadow models.
    Users must ensure consistency between the provided dataset and the one used
    to train the local models.

    **Warning:**
    If the training of the shadow models was not done correctly (e.g., respecting
    the resampling masks), MIAs will silently fail.
    """

    model_paths: list[Path]
    model_loader: Callable[[Path], LocalModelT]
    model_signal_extractor: Callable[[LocalModelT], WrappedModelT]

    def __post_init__(self):
        """Validate consistency between model paths and resampling masks.

        Raises
        ------

        ValueError
            If the number of provided model paths does not match the number of
            masks in the resampling details.
        """
        """Validate consistency between model paths and resampling masks.

        Raises
        ------

        ValueError
            If the number of provided model paths does not match the number of
            masks in the resampling details.
        """
        if len(self.model_paths) != self.n_shadow:
            raise ValueError(
                f"Incompatibility in number of shadow models. "
                f"Got {self.n_shadow} masks for {len(self.model_paths)} paths. "
            )

    def get_model_signals(self, i: int, dataloader: Iterable[BatchT], signal_extractor: SignalExtractor) -> Signal:
        """Extract signals for a specific local model.

        This method loads the model from disk, wraps it, and computes signals
        over the provided dataloader.

        Parameters
        ----------

        i : int
            The index of the shadow model in `model_paths`.

        dataloader : Iterable[BatchT]
            The dataloader providing batches of data.

        signal_type : SignalType
            The type of signal to extract (e.g., 'Loss', 'Logits').

        Returns
        -------

        signals : np.ndarray
            A numpy array containing the concatenated signals for all batches.
            Shape is `(n_samples,)` for scalar signals (e.g. Loss) or
            `(n_samples, n_features)` for vector signals (e.g. Logits).
        """

        # TODO for now inference is done for the whole dataset to factorize the model_loading. It could be done
        # also on each batch, via caching the model used. Would this be more practical / closer to signal_extractors ?

        # Load model
        local_model = self.model_loader(self.model_paths[i])
        wrapped_model = self.model_signal_extractor(local_model)

        # compute mia score for each batch separately
        batch_scores = [signal_extractor.extract(wrapped_model, batch) for batch in dataloader]

        # Concatenate batches
        signals = np.concatenate(batch_scores)

        return signals
