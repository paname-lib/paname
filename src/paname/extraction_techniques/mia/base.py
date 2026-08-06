# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Base classes for membership inference attacks."""

from abc import ABC, abstractmethod
from typing import Generic, Sequence

import numpy as np
from sklearn.exceptions import NotFittedError

from paname.io.dataset import DataloaderBuilder, MIADataset
from paname.typing import BatchT, MIAScore, ModelWrapperT, SignalBatch

class AbstractMIA(ABC, Generic[ModelWrapperT, BatchT]):
    """MIAs score the likelihood that a data sample was member of a model's training set.

    Parameters
    ----------

    model_wrapper : ModelWrapperT
        The target model or model wrapper which conformity we want to assess.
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

class SignalBasedAbstractMIA(ABC, Generic[ModelWrapperT, BatchT]):
    # TODO refine output type depending on the child implems

    requires_fitting: bool = True  # Whether fit_mia is required before running compute_mia_score

    def __init__(self, model_wrapper: ModelWrapperT):
        self._model_wrapper = model_wrapper
        
    @abstractmethod
    def _acquire_signals(self, mia_dataset: MIADataset, **kwargs) -> Sequence[SignalBatch]:
        """
        This methods aims at getting the signal from the extractor to feed the `compute_mia_score_from_precomputed`
        """
        raise NotImplementedError()
    
    @abstractmethod
    @staticmethod
    def compute_mia_score_from_signals(signals: Sequence[SignalBatch], **kwargs) -> MIAScore:
        raise NotImplementedError()
    
    def compute_mia_score(self, mia_dataset: MIADataset) -> MIAScore:
        signals = self._acquire_signals(mia_dataset)
        return self.compute_mia_score_from_signals(signals)
    