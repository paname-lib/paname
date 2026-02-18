# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

from abc import ABC, abstractmethod
from typing import Any, Generic, TypeVar

import numpy as np
from tqdm import tqdm

from paname.io.dataset import DataloaderBuilder, MIADataset


MIAScore = np.ndarray
BatchT = TypeVar("BatchT")
# SignalT = TypeVar("SignalT") #TODO use intermediate callable Signal object ? (GradientNorm, Loss, Logits ...)


class AbstractMIA(ABC, Generic[BatchT]):
    """MIAs score the likelihood that a data sample was member of a model's training set."""

    def __init__(self, signal_extractor: Any):  # TODO Should we replace Any with e.g. BaseEstimator ?
        self._signal_extractor = signal_extractor
        # TODO add ShadowModelPool
        # TODO add MIA card (threat model, paper link ...)
        # TODO add requires_fitting property
        # TODO add a method for threshold calibration

    @abstractmethod
    def fit_mia(self, mia_dataset: MIADataset, dataloader_builder: DataloaderBuilder[BatchT]) -> None:
        """Fit the MIA.

        - Some MIA require fitting :
            - fitting n shadow models for RMIA
            - fitting attack model for AttackModel MIA
            ...
        - Some MIA do not require fitting :
            - signal-based MIA (e.g. loss, norm of gradient ... )
            - signal-based MIA with an already trained reference model
            ...

        """
        pass

    @abstractmethod
    def compute_batch_mia_score(self, batch: BatchT) -> MIAScore:
        """Computes mia scores for a single batch. Must return a 1D array of mia scores."""
        raise NotImplementedError

    def compute_mia_score(self, mia_dataset: MIADataset, dataloader_builder: DataloaderBuilder[BatchT]) -> MIAScore:
        """Computes the continuous mia score on dataset. The higher the score the higher the chance to be a member.

        By default compute_mia_score computes per-batch (per-sample) score, but this behaviour can be
        overrided in child classes.


        To be used with :
            - direct signal-extraction based MIA (e.g. loss, norm of gradient)
        Override if :
            - raw data is required (e.g. neighborhood attack builds neighbor from mia_dataset, although we could
            also use "rich" batch that contain both raw and processed data).

        On threat model & current mia interface :
        Note that dataloader_builder includes both target model preprocessing & collate logics. We provide these for
        now, in order to give as much freedom as possible to build attacks. However, knowing true preprocessing &
        collate logics is part of the threat model. Be watchful of data leakage in the cases it is not assumed that
        the attacker has these information.

        On output determinism :
        Note that implementation of the wrapper must ensure deterministic behavior (e.g., disabling dropout/batch-norm).

        On exceeding memory with signals (e.g. with LLM logits):
            - Save on disk with Memory Mapping ?
            - Use fromiter :
                batch_scores_generator = (self.compute_batch_mia_score(batch) for batch in dataloader)
                flat_generator = itertools.chain.from_iterable(batch_scores_generator)
                mia_scores = np.fromiter(flat_generator, dtype=np.float32, count=total_count)
        """

        # User provided dataloader builder for arrow table dataset
        dataloader = dataloader_builder(mia_dataset)

        # compute mia score for each batch separately
        batch_scores = [self.compute_batch_mia_score(batch) for batch in tqdm(dataloader)]

        # Concatenate batches
        return np.concatenate(batch_scores)
