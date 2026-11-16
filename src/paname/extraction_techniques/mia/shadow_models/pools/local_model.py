# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Generic, TypeVar, cast

import numpy as np

from paname.extraction_techniques.mia.shadow_models.pools.base import (
    AbstractShadowModelPool,
)
from paname.signal_extraction.extractors import SignalExtractor
from paname.typing import ArraySignal, DataT, LabelSignal, ModelWrapperT, ScalarSignal


LocalModelT = TypeVar("LocalModelT")


@dataclass
class LocalModelShadowModelPool(
    AbstractShadowModelPool[DataT, ModelWrapperT, LabelSignal | ScalarSignal | ArraySignal],
    Generic[LocalModelT, DataT, ModelWrapperT],
):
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

    model_wrapper : Callable[[LocalModelT], ModelWrapperT]
        A function that wraps the loaded model into a Paname-compatible format
        (e.g., a Huggingface wrapper, a Sklearn wrapper, etc.) that may inherit
        from ModelWrapperT (e.g., LossModelWrapper, LogitsModelWrapper).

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
    """

    model_paths: list[Path]
    model_loader: Callable[[Path], LocalModelT]
    model_wrapper: Callable[[LocalModelT], ModelWrapperT]

    def __post_init__(self):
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

    def get_model_signals(
        self,
        i: int,
        dataloader: Iterable[DataT],
        signal_extractor: SignalExtractor[DataT, ModelWrapperT, LabelSignal | ScalarSignal | ArraySignal],
    ) -> LabelSignal | ScalarSignal | ArraySignal:
        """Extract signals for a specific local model.

        This method loads the model from disk, wraps it, and computes signals
        over the provided dataloader.

        Parameters
        ----------

        i : int
            The index of the shadow model in `model_paths`.

        dataloader : Iterable[DataT]
            The dataloader providing batches of data.

        signal_extractor : SignalExtractor
            Class that encapsulates the type of signal computation from model & batch.

        Returns
        -------

        signals : LabelSignal | ScalarSignal | ArraySignal
            A numpy array containing the concatenated signals for all batches.
            Shape is `(n_samples,)` for scalar signals (e.g. Loss) or
            `(n_samples, n_features)` for vector signals (e.g. Logits).
        """

        # Load model
        local_model = self.model_loader(self.model_paths[i])
        wrapped_model = self.model_wrapper(local_model)

        # compute signals for each batch separately
        batch_signals = [signal_extractor.extract(wrapped_model, batch) for batch in dataloader]

        # Concatenate batches
        signals = cast(LabelSignal | ScalarSignal | ArraySignal, np.concatenate(batch_signals))

        return signals
