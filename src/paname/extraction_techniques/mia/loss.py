# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

"""Loss-based membership inference attacks."""

from typing import TypeVar

import numpy as np

from paname.extraction_techniques.mia.base import AbstractMIA, MIACard
from paname.io.dataset import DataloaderBuilder, MIADataset
from paname.signal_extraction.estimators.base import LossEstimator


BatchT = TypeVar("BatchT")
MIAScore = np.ndarray


class LossMIA(AbstractMIA[BatchT]):

    requires_fitting: bool = False
    _estimator: LossEstimator  # NOTE: override _estimator typing. Alternative : AbstractMIA generic over EstimatorT.

    """Membership Inference Attack (MIA) based on the loss of the target model.

    This MIA assumes that members of the training set have lower loss values
    than non-members. Therefore, the negated loss is used as the MIA score.

    Parameters
    ----------

    estimator : LossEstimator
        The estimator capable of computing the loss on a batch of data.
    """

    requires_fitting: bool = False
    _estimator: LossEstimator  # NOTE: override _estimator typing. Alternative : AbstractMIA generic over EstimatorT.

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
        pass

    def compute_batch_mia_score(self, batch: BatchT) -> MIAScore:
        """Compute the MIA score for a batch of data.

        The MIA score is defined as the opposite of the loss, so that higher scores
        indicate a higher likelihood of membership.

        Parameters
        ----------

        batch : BatchT
            The batch of data to evaluate.

        Returns
        -------

        batch_scores : np.ndarray
            A 1D array of mia scores containing the concatenated results of all batches.
            Shape: `(n_samples,)`.
        """

        return -self._estimator.get_loss(batch)
