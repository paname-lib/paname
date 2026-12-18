# SPDX-FileCopyrightText: 2026 PANAME Consortium (ANSSI, CNIL, Inria and PEReN)
#
# SPDX-License-Identifier: MIT

"""Shadow model pool backed by locally stored, already-trained models.

This module provides :class:`LocalModelShadowModelPool`, which wraps shadow
models the user has already trained on their own infrastructure (provided as
file paths plus a loader and a wrapper) for use by shadow-model-based attacks
such as LiRA, RMIA and the shadow attack-model MIA.

Shadow models are loaded through the same ``eval()`` lifecycle as the target
model: a :class:`~paname.signal_extraction.model_wrappers.base.LazyLoadModelWrapper`
is materialized per shadow model at pool initialization, and
:meth:`~LocalModelShadowModelPool.get_model_signals` queries each model inside its
``eval()`` block, deferring the disk read and wrapping to inside the lifecycle
block and releasing the model when the block exits.
"""

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Generic, cast

import numpy as np

from paname.extraction_techniques.mia.shadow_model_pool.base import (
    AbstractShadowModelPool,
)
from paname.signal_extraction.extractors import SignalExtractor
from paname.signal_extraction.model_wrappers.base import (
    LazyLoadModelWrapper,
    LocalModelT,
    WrappedModelT,
)
from paname.typing import ArraySignal, BatchT, LabelSignal, ScalarSignal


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

    model_wrapper : Callable[[LocalModelT], WrappedModelT]
        A function that wraps the loaded model into a Paname-compatible format
        (e.g., a Huggingface wrapper, a Sklearn wrapper, etc.). Must produce a
        :class:`ModelWrapperBase` subclass so that the lazy loader can expose it
        through its ``eval()`` lifecycle.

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
    model_wrapper: Callable[[LocalModelT], WrappedModelT]

    #: One lazy wrapper per shadow model, materialized once at init and reused by
    #: :meth:`get_model_signals`. Each ``eval()`` load releases the model on exit.
    _shadow_wrappers: list[LazyLoadModelWrapper[LocalModelT, WrappedModelT]] = field(init=False, repr=False)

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

        # Materialize one LazyLoadModelWrapper per shadow model. The closure
        # captures each path by default argument (a plain ``lambda:`` would close
        # over the loop variable by reference, binding every wrapper to the last path).
        self._shadow_wrappers = [
            LazyLoadModelWrapper(
                model_loader=lambda path=p: self.model_loader(path),
                model_wrapper=self.model_wrapper,
            )
            for p in self.model_paths
        ]

    def get_model_signals(
        self, i: int, dataloader: Iterable[BatchT], signal_extractor: SignalExtractor
    ) -> LabelSignal | ScalarSignal | ArraySignal:
        """Extract signals for a specific local model.

        This method computes signals over the provided dataloader using the
        per-model :class:`LazyLoadModelWrapper` materialized at pool init. The
        wrapped model is exposed inside an ``eval()`` lifecycle block (mirroring
        how the target model is queried), so it is a :class:`ModelWrapperBase`
        and is released once the block exits.

        Parameters
        ----------

        i : int
            The index of the shadow model in `model_paths`.

        dataloader : Iterable[BatchT]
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

        # compute signals for each batch separately
        with self._shadow_wrappers[i].eval() as wrapped_model:
            batch_signals = [signal_extractor.extract(wrapped_model, batch) for batch in dataloader]

        # Concatenate batches
        signals = cast(LabelSignal | ScalarSignal | ArraySignal, np.concatenate(batch_signals))

        return signals
