# SPDX-FileCopyrightText: 2026 PANAME Consortium (ANSSI, CNIL, Inria and PEReN)
#
# SPDX-License-Identifier: MIT

"""Base classes for membership inference attacks."""

from abc import ABC, abstractmethod
from typing import Any, Generic, NamedTuple

from paname.extraction_techniques.configurable import Configurable
from paname.extraction_techniques.mia.shadow_model_pool.local_model import LocalModelShadowModelPool
from paname.io.dataset import DataloaderBuilder, PanameDataset
from paname.typing import (
    DataT,
    MIAScore,
    ModelWrapperT,
)


class AbstractMIA(Configurable, ABC, Generic[ModelWrapperT, DataT]):
    """Legacy interface for compatibility of MIAs that are too complex to decompose
    between signal extraction and scoring logic
    """

    requires_fitting: bool = True  # Whether fit_mia is required before running compute_mia_score

    def __init__(self, model_wrapper: ModelWrapperT):
        self._model_wrapper = model_wrapper

    @property
    def is_fitted(self) -> bool:
        """Whether the MIA has been fitted.

        Returns ``False`` in the legacy base class; subclasses override it to
        report whether :meth:`fit_mia` has been called (and, for attacks that
        require calibration, that the calibration succeeded).
        """
        return False

    @abstractmethod
    def fit_mia(self, mia_dataset: PanameDataset, dataloader_builder: DataloaderBuilder[DataT]) -> None:
        """Fit the MIA.

        Some MIAs require fitting (e.g. fitting n shadow models for RMIA,
        fitting binary classifier for Shokri et al 2017), while others do not
        (e.g. signal-based MIA like loss or gradient norm).

        Parameters
        ----------

        mia_dataset : PanameDataset
            The dataset used to fit the MIA.

        dataloader_builder : DataloaderBuilder[DataT]
            A callable that returns an iterable dataloader over the dataset.
        """
        ...

    @abstractmethod
    def compute_mia_score(self, mia_dataset: PanameDataset, dataloader_builder: DataloaderBuilder[DataT]) -> MIAScore:
        """Compute the continuous MIA score on dataset.

        The higher the score the higher the chance to be a member.
        Subclacces may implement the scoring logic at different levels : sample, batch or dataset.
        It should remain as much as possible backend-agnostic

        This method is typically used with direct signal-extraction based MIA
        (e.g. loss, norm of gradient).

        Parameters
        ----------

        mia_dataset : PanameDataset
            The dataset to score.

        dataloader_builder : DataloaderBuilder[DataT]
            A callable that returns an iterable dataloader over the dataset.

        Returns
        -------

        mia_scores : np.ndarray
            A 1D array of MIA scores, one per sample. Shape: `(n_samples,)`.

        Notes
        -----
        **On threat model & current mia interface:**
        Note that dataloader_builder includes both target model preprocessing & collate logics.
        We provide these for now, in order to give as much freedom as possible to build extraction techniques.
        However, knowing true preprocessing & collate logics is part of the threat model.
        Be watchful of data leakage in the cases it is not assumed that the auditing party has these information.

        On output determinism :
        Note that implementation of the wrapper must ensure deterministic behavior (e.g., disabling dropout/batch-norm).
        """

        raise NotImplementedError


class SignalBasedAbstractMIA(AbstractMIA[ModelWrapperT, DataT], ABC):
    """New Interface for MIAs decomposing signal extraction and scoring logic

    These MIAs first extract raw *signals* from target model over the whole
    dataset (:meth:`_acquire_signals`), then turn those signals into membership
    scores (:meth:`compute_mia_score_from_signals`).
    """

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
    def _acquire_signals(self, mia_dataset: PanameDataset, dataloader_builder: DataloaderBuilder[DataT]) -> NamedTuple:
        """Acquire the raw (cacheable) signals for the MIA over the whole dataset.

        Parameters
        ----------
        mia_dataset : PanameDataset
            The dataset to compute the membership scores on.
        dataloader_builder : DataloaderBuilder[DataT]
            A callable that returns an iterable dataloader over the dataset.

        Returns
        -------
        signals : NamedTuple
            A NamedTuple of extracted signals (e.g. loss, causal log-probabilities).
            Its field names must match the keyword parameters of
            :meth:`compute_mia_score_from_signals`.

        Notes
        -----
        caution : full-dataset signals may not fit in memory (e.g. LLM logits over the whole dataset)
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

    def compute_mia_score(self, mia_dataset: PanameDataset, dataloader_builder: DataloaderBuilder[DataT]) -> MIAScore:
        """Compute the continuous MIA score on the dataset.

        This method extracts the raw signals via :meth:`_acquire_signals`, then converts
        them into per-sample membership scores via :meth:`compute_mia_score_from_signals`,
        forwarding both the extracted signals and the instance parameters
        (:meth:`_parameters`).

        Parameters
        ----------
        mia_dataset : PanameDataset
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
