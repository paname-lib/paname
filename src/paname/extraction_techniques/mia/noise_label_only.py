# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

"""Label-only membership inference attacks based on resistance of label to random noise."""

from typing import TypeVar

import numpy as np

from paname.extraction_techniques.abstract_mia import AbstractMIA
from paname.perturbator.base import PerturbationEstimator
from paname.io.dataset import DataloaderBuilder, MIADataset
from paname.signal_extraction.model_wrappers.base import TrueAndPredictedLabelModelWrapper


BatchT = TypeVar("BatchT")
MIAScore = np.ndarray


class NoiseLabelOnlyMIA(AbstractMIA[BatchT]):
    """Membership Inference Attack based on on resistance of label to random noise.

    This attack assumes that labels of members of the training set have
    lower resistance to random noise than non-members.

    Parameters
    ----------

    model_wrapper : TrueAndPredictedLabelModelWrapper
        The model wrapper capable of computing the true and predicted labels on a batch of data.
    """

    def __init__(
        self,
        model_wrapper: TrueAndPredictedLabelModelWrapper,
        perturbation_estimator: PerturbationEstimator,
        n_queries: int = 25,
    ):
        super().__init__(model_wrapper)
        self.perturbation_estimator = perturbation_estimator
        self.n_queries = n_queries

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

        # Get true labels once
        true_labels = self.model_wrapper.get_true_labels(batch)

        correct_counts = np.zeros_like(true_labels, dtype=int)
        for _ in range(self.n_queries):

            # Create Gaussian noise
            perturbated_batch = self.perturbation_estimator.perturbate(batch)

            # Predict labels on perturbed batch
            predicted_labels = self.model_wrapper.get_predicted_labels(perturbated_batch)

            # Increment correct_counts to estimate accuracy
            correct_counts += predicted_labels == true_labels

        return 1.0 - (correct_counts / self.n_queries)
