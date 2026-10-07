# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Base classes for membership inference attacks."""

from abc import ABC, abstractmethod
from typing import Any, Generic, NamedTuple

import numpy as np
from sklearn.exceptions import NotFittedError

from paname.extraction_techniques.mia.shadow_models.local_model import LocalModelShadowModelPool
from paname.io.dataset import DataloaderBuilder, MIADataset
from paname.typing import (
    BatchT,
    DataT,
    MIAScore,
    ModelWrapperT,
)


class AbstractMIA(ABC, Generic[ModelWrapperT, BatchT]):
    """Legacy interface for compatibility of MIAs that are too complex to decompose
    between signal extraction and attack logic
    """

    requires_fitting: bool = True  # Whether fit_mia is required before running compute_mia_score

    def __init__(self, model_wrapper: ModelWrapperT):
        self._model_wrapper = model_wrapper

    @property
    def is_fitted(self) -> bool:
        return False

    @abstractmethod
    def fit_mia(self, mia_dataset: MIADataset, dataloader_builder: DataloaderBuilder[BatchT]) -> None:
        """Fit the MIA.

        Some MIAs require fitting (e.g. fitting n shadow models for RMIA,
        fitting binary classifier for Shokri et al 2017), while others do not
        (e.g. signal-based MIA like loss or gradient norm).

        Parameters
        ----------

        mia_dataset : MIADataset
            The dataset used to fit the MIA.

        dataloader_builder : DataloaderBuilder[BatchT]
            A callable that returns an iterable dataloader over the dataset.
        """
        ...

    @abstractmethod
    def compute_batch_mia_score(self, batch: BatchT) -> MIAScore:
        """Compute MIA scores for a single batch.

        Must return a 1D array of MIA scores. Higher score = more likely member.

        Parameters
        ----------

        batch : BatchT
            A batch of data from the dataloader.

        Returns
        -------

        batch_scores : MIAScore
            A 1D array of MIA scores.
        """
        raise NotImplementedError

    def compute_mia_score(self, mia_dataset: MIADataset, dataloader_builder: DataloaderBuilder[BatchT]) -> MIAScore:
        """Compute the continuous MIA score on dataset.

        The higher the score the higher the chance to be a member.
        By default this method computes per-batch (per-sample) scores, but this behavior
        can be overridden in child classes.

        This method is typically used with direct signal-extraction based MIA
        (e.g. loss, norm of gradient).

        Override if :
        - raw data is required (e.g. "neighborhood MIA" builds neighbor from mia_dataset, although we could
        also use "rich" batch that contain both raw and processed data).

        Parameters
        ----------

        mia_dataset : MIADataset
            The dataset to score.

        dataloader_builder : DataloaderBuilder[BatchT]
            A callable that returns an iterable dataloader over the dataset.

        Returns
        -------

        batch_scores : np.ndarray
            A 1D array of MIA scores containing the concatenated results of all batches.
            Shape: `(n_samples,)`.

        Notes
        -----
        **On threat model & current mia interface:**
        Note that dataloader_builder includes both target model preprocessing & collate logics.
        We provide these for now, in order to give as much freedom as possible to build extraction techniques.
        However, knowing true preprocessing & collate logics is part of the threat model.
        Be watchful of data leakage in the cases it is not assumed that the auditing party has these information.

        On output determinism :
        Note that implementation of the wrapper must ensure deterministic behavior (e.g., disabling dropout/batch-norm).

        On exceeding memory with signals (e.g. with LLM logits):
            - Save on disk with Memory Mapping ?
            - Use fromiter :
                batch_scores_generator = (self.compute_batch_mia_score(batch) for batch in dataloader)
                flat_generator = itertools.chain.from_iterable(batch_scores_generator)
                mia_scores = np.fromiter(flat_generator, dtype=np.float32, count=total_count)
        """

        # MIA must be already fitted if it requires fitting
        if self.requires_fitting and not self.is_fitted:
            raise NotFittedError(f"{self.__class__.__name__} must be fitted first.")

        # User provided dataloader builder for arrow table dataset
        dataloader = dataloader_builder(mia_dataset)

        # compute mia score for each batch separately
        batch_scores = [self.compute_batch_mia_score(batch) for batch in dataloader]

        # Concatenate batches
        return np.concatenate(batch_scores)


class SignalBasedAbstractMIA(ABC, Generic[ModelWrapperT, DataT]):
    """New Interface for MIAs decomposing signal extraction and attack logic

    Instead of working per-batch, these MIAs first extract raw *signals* from the
    target model over the whole dataset (:meth:`_acquire_signals`), then turn those
    signals into membership scores (:meth:`compute_mia_score_from_signals`).
    """

    requires_fitting: bool = True

    def __init__(self, model_wrapper: ModelWrapperT):
        self._model_wrapper = model_wrapper

    @abstractmethod
    def fit_mia(self, mia_dataset: MIADataset, dataloader_builder: DataloaderBuilder[DataT]) -> None:
        """Fit the MIA.

        Some MIAs require fitting (e.g. fitting n shadow models for RMIA,
        fitting binary classifier for Shokri et al 2017), while others do not
        (e.g. signal-based MIA like loss or gradient norm).

        Parameters
        ----------

        mia_dataset : MIADataset
            The dataset used to fit the MIA.

        dataloader_builder : DataloaderBuilder[BatchT]
            A callable that returns an iterable dataloader over the dataset.
        """
        ...

    @property
    def _parameters(self) -> dict[str, Any]:
        """Instance-level parameters forwarded to :meth:`compute_mia_score_from_signals`.

        Override in subclasses to expose tuning knobs (e.g. ``k`` for Min-K% Prob).
        The returned dict is merged into the keyword arguments of
        :meth:`compute_mia_score_from_signals`, alongside the raw signals from
        :meth:`_acquire_signals`. By default no parameters are exposed.
        """
        return {}

    @abstractmethod
    def _acquire_signals(self, mia_dataset: MIADataset, dataloader_builder: DataloaderBuilder[DataT]) -> NamedTuple:
        """Acquire the raw (cacheable) signals for the MIA over the whole dataset.

        Parameters
        ----------
        mia_dataset : MIADataset
            The dataset to compute the membership scores on.
        dataloader_builder : DataloaderBuilder[DataT]
            A callable that returns an iterable dataloader over the dataset.

        Returns
        -------
        signals : NamedTuple
            A NamedTuple of extracted signals (e.g. loss, causal log-probabilities).
            Its field names must match the keyword parameters of
            :meth:`compute_mia_score_from_signals`.
        """
        raise NotImplementedError()

    @staticmethod
    @abstractmethod
    def compute_mia_score_from_signals(*args, **kwargs) -> MIAScore:
        """Compute MIA scores from precomputed signals.

        Parameters
        ----------
        *args
            Positional signal arguments.
        **kwargs
            Keyword signal arguments. These come from `signals._asdict()` of the
            NamedTuple returned by :meth:`_acquire_signals`, merged with the
            instance parameters returned by :meth:`_parameters`.

        Returns
        -------
        mia_scores : np.ndarray
            A 1D array of MIA scores. Shape: `(n_samples,)`.
        """
        raise NotImplementedError()

    def compute_mia_score(self, mia_dataset: MIADataset, dataloader_builder: DataloaderBuilder[DataT]) -> MIAScore:
        """Compute the continuous MIA score on the dataset.

        This method extracts the raw signals via :meth:`_acquire_signals`, then converts
        them into per-sample membership scores via :meth:`compute_mia_score_from_signals`,
        forwarding both the extracted signals and the instance parameters
        (:meth:`_parameters`).

        Parameters
        ----------
        mia_dataset : MIADataset
            The dataset to score.
        dataloader_builder : DataloaderBuilder[DataT]
            A callable that returns an iterable dataloader over the dataset.

        Returns
        -------
        mia_scores : np.ndarray
            A 1D array of MIA scores. Shape: `(n_samples,)`.
        """
        signals = self._acquire_signals(mia_dataset, dataloader_builder)
        return self.compute_mia_score_from_signals(**signals._asdict(), **self._parameters)


class AbstractShadowMIA(SignalBasedAbstractMIA[ModelWrapperT, DataT]):
    """Abstract MIA that requires Shadow Model Pool.

    Parameters
    ----------
    model_wrapper : ModelWrapperT
        The target model or model wrapper which conformity we want to assess.
    shadow_model_pool : LocalModelShadowModelPool
        The pool of shadow models.
    """

    def __init__(self, model_wrapper: ModelWrapperT, shadow_model_pool: LocalModelShadowModelPool):
        SignalBasedAbstractMIA.__init__(self, model_wrapper)
        self.shadow_model_pool = shadow_model_pool
