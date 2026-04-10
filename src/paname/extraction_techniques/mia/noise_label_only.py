# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Label-only MIAs based on resistance of label to random noise."""

from typing import TypeVar

import numpy as np

from paname.extraction_techniques.mia.base import AbstractMIA
from paname.io.dataset import DataloaderBuilder, MIADataset
from paname.perturbator.base import PerturbationEstimator
from paname.signal_extraction.model_wrappers.base import TrueAndPredictedLabelModelWrapper


BatchT = TypeVar("BatchT")
MIAScore = np.ndarray


class NoiseLabelOnlyMIA(AbstractMIA[BatchT]):
    """MIA based on resistance of predicted label to random noise.

    This extraction technique assumes that labels of members of the training set are
    more robust to random noise than non-members.

    Parameters
    ----------

    model_wrapper : TrueAndPredictedLabelModelWrapper
        The model wrapper capable of computing the true and predicted labels on a batch of data.
    perturbation_estimator : PerturbationEstimator
        Encodes the perturbation applied on batch to get a perturbed batch.
    n_queries : int
        Number of perturbations applied per batch.
    """

    requires_fitting: bool = False
    _model_wrapper: TrueAndPredictedLabelModelWrapper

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
        pass

    def compute_batch_mia_score(self, batch: BatchT) -> MIAScore:
        """Compute the MIA score for a batch of data.

        The MIA score is defined as the empirical robustness of the predicted label
        under centered gaussian noise.
        The intuition is that training points are more robust than non-members.
        Reference : https://arxiv.org/pdf/2007.14321

        Parameters
        ----------

        batch : BatchT
            The batch of data to evaluate.

        Returns
        -------

        batch_scores : np.ndarray
            A 1D array of mia scores containing the concatenated robustness score results per input in the batch.
            Shape: `batch_size,)`.
        """

        # Get true labels once
        true_labels = self._model_wrapper.get_true_labels(batch)

        correct_counts = np.zeros_like(true_labels, dtype=int)
        for _ in range(self.n_queries):

            # Create Gaussian noise
            perturbed_batch = self.perturbation_estimator.perturb(batch)

            # Predict labels on perturbed batch
            predicted_labels = self._model_wrapper.get_predicted_labels(perturbed_batch)

            # Increment correct_counts to estimate robustness
            correct_counts += predicted_labels == true_labels

        return correct_counts / self.n_queries
