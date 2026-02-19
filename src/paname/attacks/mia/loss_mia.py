# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

from typing import TypeVar

import numpy as np

from paname.attacks.mia.abstract_mia import AbstractMIA
from paname.io.dataset import DataloaderBuilder, MIADataset
from paname.signal_extractor.base import LossEstimator


BatchT = TypeVar("BatchT")
MIAScore = np.ndarray


class LossMIA(AbstractMIA[BatchT]):

    def __init__(self, estimator: LossEstimator):
        super().__init__(estimator)

    def fit_mia(self, mia_dataset: MIADataset, dataloader_builder: DataloaderBuilder[BatchT]) -> None:
        """Dummy fitted_ parameter set to True. A-priori unused in the compute_mia_score, since requires_fitting=False.
        Might only be accessed via the check_is_fitted(loss_mia_instance)."""
        self.fitted_ = True

    def compute_batch_mia_score(self, batch: BatchT) -> MIAScore:
        """MIA score per sample is opposite of loss so that members mia_score > non-members mia_score."""
        # TODO : loss is assumed to be a np.ndarray. Ensure this at runtime ?
        # E.g. cast to numpy array to break if wrapper get_loss does not output a np.ndarray ?
        return -self._estimator.get_loss(batch)

    def __paname_tags__(self):
        """Loss MIA is stateless. Do not require fit."""
        tags = super().__paname_tags__()
        tags.requires_fit = False
        return tags

    def __paname_is_fitted__(self):
        """Return True since Loss MIA is stateless.
        NOTE: See for reference https://github.com/scikit-learn/scikit-learn/blob/d3898d9d5/
        sklearn/preprocessing/_function_transformer.py#L383
        """
        return True
