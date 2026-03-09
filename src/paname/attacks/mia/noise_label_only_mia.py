# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

"""Label-only membership inference attacks based on resistance of label to random noise."""

from typing import TypeVar

import numpy as np


from paname.attacks.mia.abstract_mia import AbstractMIA
from paname.io.dataset import DataloaderBuilder, MIADataset
from paname.attacks.mia.utils.perturbation_estimator.base import PerturbationEstimator
from paname.signal_extractor.base import LabelsEstimator

BatchT = TypeVar("BatchT")
MIAScore = np.ndarray


class NoiseLabelOnlyMIA(AbstractMIA[BatchT]):
    """Membership Inference Attack based on on resistance of label to random noise.

    This attack assumes that labels of members of the training set have
    lower resistance to random noise than non-members.

    Parameters
    ----------

    estimator : LabelsEstimator
        The estimator capable of computing the labels on a batch of data.
    """

    def __init__(self, estimator: LabelsEstimator, perturbation_estimator: PerturbationEstimator):
        super().__init__(estimator)
        self.perturbation_estimator = perturbation_estimator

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

    def compute_batch_mia_score(self, batch: BatchT, n_queries: int = 25) -> MIAScore:
        """Compute the MIA score for a batch of data.

        The MIA score is defined as the empirical probability of changing the predicted label
        under centered gaussian noise.

        Parameters
        ----------

        batch : BatchT
            The batch of data to evaluate.

        n_queries : int, default=25
            The number of times each input is perturbated.


        Returns
        -------

        batch_scores : np.ndarray
            A 1D array of mia scores containing the concatenated robustness score results per input in the batch.
            Shape: `batch_size,)`.
        """
        inputs, labels = batch
        batch_size = inputs.shape[0]
        correct_counts = np.zeros(batch_size)
        

        for _ in range(n_queries):
            # Create Gaussian noise

            perturbated_inputs = self.perturbation_estimator.perturbate(inputs)

            predicted_labels = self._estimator.get_labels(perturbated_inputs)
            correct_counts += (predicted_labels == labels).astype(float)

        return correct_counts / n_queries
