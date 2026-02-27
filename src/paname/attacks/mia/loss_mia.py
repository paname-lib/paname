# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

"""Loss-based membership inference attacks."""

from typing import TypeVar

import numpy as np

from paname.attacks.mia.abstract_mia import AbstractMIA
from paname.io.dataset import DataloaderBuilder, MIADataset
from paname.signal_extractor.base import LossEstimator


BatchT = TypeVar("BatchT")
MIAScore = np.ndarray


class LossMIA(AbstractMIA[BatchT]):
    """Membership Inference Attack based on the loss of the target model.

    This attack assumes that members of the training set have lower loss values
    than non-members. Therefore, the negated loss is used as the MIA score.

    Parameters
    ----------

    estimator : LossEstimator
        The estimator capable of computing the loss on a batch of data.
    """

    def __init__(self, estimator: LossEstimator):
        super().__init__(estimator)

    def fit_mia(self, mia_dataset: MIADataset, dataloader_builder: DataloaderBuilder[BatchT]) -> None:
        """Fit the MIA.

        Parameters
        ----------

        mia_dataset : MIADataset
            The dataset used for fitting.

        dataloader_builder : DataloaderBuilder[BatchT]
            The function to create dataloaders.

        Raises
        ------

        NotImplementedError
            Always raises this error as fitting is not yet supported.
        """
        # TODO does running fit_mia in LossMIA implictely indicate the use of shadow models ?
        raise NotImplementedError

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
        # TODO : loss is assumed to be a np.ndarray. Ensure this at runtime ?
        # E.g. cast to numpy array to break if wrapper get_loss does not output a np.ndarray ?
        return -self._estimator.get_loss(batch)
