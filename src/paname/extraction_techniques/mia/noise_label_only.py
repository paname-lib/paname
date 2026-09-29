# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Label-only MIAs based on resistance of label to random noise."""

from typing import TypeVar

import numpy as np

from paname.extraction_techniques.mia.base import AbstractMIA
from paname.io.dataset import DataloaderBuilder, MIADataset
from paname.perturbator.base import PerturbationEstimator
from paname.signal_extraction.extractors import (
    PredictedLabelExtractor,
    TrueLabelExtractor,
)
from paname.signal_extraction.model_wrappers.base import (
    TrueAndPredictedLabelModelWrapper,
)
from paname.signal_extraction.signal_spec import SignalSpec

BatchT = TypeVar("BatchT")
MIAScore = np.ndarray


class NoiseLabelOnlyMIA(AbstractMIA[TrueAndPredictedLabelModelWrapper, BatchT]):
    r"""
    Label-Only Robustness Membership Inference Attack.

    This attack is designed for strictly black-box scenarios where the adversary
    can only observe the model's final predicted label, not its internal
    probabilities or loss. It relies on the "robustness" hypothesis of training
    data.

    **Overview**

    Membership is inferred by measuring how resistant a model's prediction is
    to small perturbations of the input. Because models are often
    over-optimized (overfit) on their training data, members typically reside
    in "flatter" regions of the decision boundary. Consequently, a member's
    predicted label is more likely to remain constant when noise is added to
    the input compared to a non-member.

    .. note::
        **Reference:**
        Li, D., & Zhang, Y. (2020).
        *Label-Only Membership Inference Attacks*.
        `arXiv:2007.14321 <https://arxiv.org/abs/2007.14321>`_

    **Mathematical Principle**

    Given an input :math:`x`, its true label :math:`y`, and a target model :math:`f`,
    we apply :math:`N` random perturbations :math:`\eta \sim \mathcal{P}`. The
    membership score :math:`S(x)` is the empirical probability that the model
    retains the correct prediction:

    .. math::
       S(x) = \frac{1}{N} \sum_{i=1}^{N} \mathbb{I}(f(x + \eta_i) = y)

    Where :math:`\mathbb{I}(\cdot)` is the indicator function. A higher score
    indicates higher robustness, suggesting a higher likelihood of membership.

    **Threat Model**

    +-----------------------+-------------------------------------------------------+
    | Attribute             | Description                                           |
    +=======================+=======================================================+
    | **Knowledge**         | Label-Only (Hard labels only)                         |
    +-----------------------+-------------------------------------------------------+
    | **Signal**            | Prediction Robustness                                 |
    +-----------------------+-------------------------------------------------------+
    | **Computation**       | Medium (:math:`N` queries per sample)                 |
    +-----------------------+-------------------------------------------------------+
    | **Data Requirements** | None (Reference-free)                                 |
    +-----------------------+-------------------------------------------------------+

    Parameters
    ----------
    model_wrapper : TrueAndPredictedLabelModelWrapper
        The model wrapper providing the ground truth and predicted labels.
    perturbation_estimator : PerturbationEstimator
        The component responsible for applying noise (e.g., Gaussian,
        adversarial) to the input batches.
    n_queries : int, default=25
        The number of perturbed versions to generate per sample. Increasing
        this improves the statistical estimate of robustness but increases
        computational cost.

    See Also
    --------
    :class:`paname.extraction_techniques.mia.loss_mia.LossMIA`
        A simpler attack for when loss values are available.
    """

    requires_fitting: bool = False

    # perturbed_predicted_labels are the predicted labels on n_queries perturbed copies of
    # the audited samples (stacked on axis 0). They are an MIA-owned derivative of the
    # audit set, generated via self.perturbation_estimator, and cannot be produced by a
    # generic collector.
    signal_requirements = {
        "true_labels": SignalSpec(TrueLabelExtractor()),
        "perturbed_predicted_labels": SignalSpec(PredictedLabelExtractor(), dataset="perturbed", stack_axis=0),
    }

    def __init__(
        self,
        model_wrapper: TrueAndPredictedLabelModelWrapper,
        perturbation_estimator: PerturbationEstimator,
        n_queries: int = 25,
    ):
        super().__init__(model_wrapper)
        self.perturbation_estimator = perturbation_estimator
        self.n_queries = n_queries

    def fit_mia(self, mia_dataset: MIADataset, dataloader_builder: DataloaderBuilder[BatchT]) -> None: ...

    @staticmethod
    def compute_mia_score_from_signals(true_labels: np.ndarray, perturbed_predicted_labels: np.ndarray) -> MIAScore:
        """Compute the label-only robustness score from precomputed labels.

        Parameters
        ----------
        true_labels : np.ndarray
            True labels of the audited samples. Shape: ``(n_samples,)``.
        perturbed_predicted_labels : np.ndarray
            Predicted labels of the target model on perturbed copies of the samples.
            Shape: ``(n_queries, n_samples)``.

        Returns
        -------
        mia_scores : np.ndarray
            A 1D array of empirical robustness scores in ``[0, 1]``. Shape: ``(n_samples,)``.
        """
        return (perturbed_predicted_labels == true_labels).mean(axis=0)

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

        true_labels_extractor = self.signal_requirements["true_labels"].extractor
        predicted_label_extractor = self.signal_requirements["perturbed_predicted_labels"].extractor

        # Get true labels once
        true_labels = true_labels_extractor.extract(self._model_wrapper, batch)

        # Predict labels on n_queries perturbed copies of the batch
        perturbed_predicted_labels = np.stack(
            [
                predicted_label_extractor.extract(self._model_wrapper, self.perturbation_estimator.perturb(batch))
                for _ in range(self.n_queries)
            ]
        )

        return self.compute_mia_score_from_signals(true_labels, perturbed_predicted_labels)
