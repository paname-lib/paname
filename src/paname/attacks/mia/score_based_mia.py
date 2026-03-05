# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

from typing import Generic, TypeVar

import numpy as np

from paname.attacks.mia.abstract_mia import AbstractMIA
from paname.io.dataset import DataloaderBuilder, MIADataset
from paname.signal_extractor.base import LossEstimator
from paname.signal_extractor.signal import LossSignal, SignalExtractor


BatchT = TypeVar("BatchT")
EstimatorT = TypeVar("EstimatorT")
ExtractorT = TypeVar("ExtractorT", bound=SignalExtractor)

MIAScore = np.ndarray


class ScoreBasedMIA(AbstractMIA[BatchT], Generic[BatchT, EstimatorT, ExtractorT]):

    def __init__(self, estimator: EstimatorT, signal_extractor: ExtractorT):
        super().__init__(estimator)
        self.signal_extractor = signal_extractor

    def fit_mia(self, mia_dataset: MIADataset, dataloader_builder: DataloaderBuilder[BatchT]) -> None:
        # TODO does running fit_mia in ScoreBasedMIA implictely indicate the use of shadow models ?
        raise NotImplementedError

    def compute_batch_mia_score(self, batch: BatchT) -> MIAScore:
        """Default behaviour returns directly the signal."""

        raw_signal = self.signal_extractor.extract(self._estimator, batch)
        return np.asarray(raw_signal)


class LossMIA(ScoreBasedMIA[BatchT, LossEstimator, LossSignal]):
    """Membership Inference Attack based on the model's loss."""

    def __init__(self, estimator: LossEstimator):
        loss_signal = LossSignal()
        super().__init__(estimator, loss_signal)

    def compute_batch_mia_score(self, batch: BatchT) -> MIAScore:
        """MIA score per sample is opposite of loss so that members mia_score > non-members mia_score."""
        # TODO : loss is assumed to be a np.ndarray. Ensure this at runtime ?
        # E.g. cast to numpy array to break if wrapper get_loss does not output a np.ndarray ?
        raw_score = super().compute_batch_mia_score(batch)
        return -raw_score
