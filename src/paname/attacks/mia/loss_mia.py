# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

from typing import TypeVar

import numpy as np

from paname.attacks.mia.abstract_mia import AbstractMIA, MIACard
from paname.io.dataset import DataloaderBuilder, MIADataset
from paname.signal_extractor.base import LossEstimator


BatchT = TypeVar("BatchT")
MIAScore = np.ndarray


class LossMIA(AbstractMIA[BatchT]):

    requires_fitting: bool = False
    attack_card = MIACard(
        name="Loss Threshold MIA",
        paper_link="https://arxiv.org/abs/1709.01604",
        year=2018,
        description="Score based MIA using the loss.",
        required_model_access="Black-Box",
        requires_retraining=False,
        fit_data_requirement="none",
        data_modality="agnostic",
        threat_model_description="Requires access to the target model's loss values for given inputs.",
    )

    def __init__(self, estimator: LossEstimator):
        super().__init__(estimator)

    def fit_mia(self, mia_dataset: MIADataset, dataloader_builder: DataloaderBuilder[BatchT]) -> None:
        """Dummy fitted_ parameter set to True. A-priori unused in the compute_mia_score, since tag requires_fit=False.
        Might only be accessed via the check_is_fitted(loss_mia_instance)."""
        pass

    def compute_batch_mia_score(self, batch: BatchT) -> MIAScore:
        """MIA score per sample is opposite of loss so that members mia_score > non-members mia_score."""
        # TODO : loss is assumed to be a np.ndarray. Ensure this at runtime ?
        # E.g. cast to numpy array to break if wrapper get_loss does not output a np.ndarray ?
        return -self._estimator.get_loss(batch)
