# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Label-only MIAs based on resistance of label to random noise."""

from itertools import chain
from typing import NamedTuple

import numpy as np

from paname.extraction_techniques.mia.base import SignalBasedAbstractMIA
from paname.io.dataset import DataloaderBuilder, MIADataset
from paname.perturbators.base import PerturbationResult
from paname.perturbators.gaussian import GaussianNoisePerturbator
from paname.signal_extraction.extractors import PredictedLabelExtractor, TrueLabelExtractor
from paname.signal_extraction.model_wrappers.base import TrueAndPredictedLabelModelWrapper
from paname.typing import MIAScore, LabelSignal, ScikitData, TorchData


class NoiseLabelOnlySignal(NamedTuple):
    """Signals extracted by :class:`MinKProbMIA._acquire_signals`."""

    true_labels: LabelSignal
    perturbated_pred_labels: tuple[LabelSignal, ...]
    
class NoiseLabelOnlyMIA(SignalBasedAbstractMIA[TrueAndPredictedLabelModelWrapper, ScikitData | TorchData]):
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
    pertubator : GaussianNoisePerturbator
        The component responsible for applying noise (e.g., Gaussian,
        adversarial) to the input batches.
    num_queries : int, default=25
        The number of perturbed versions to generate per sample. Increasing
        this improves the statistical estimate of robustness but increases
        computational cost.

    See Also
    --------
    :class:`paname.extraction_techniques.mia.loss_mia.LossMIA`
        A simpler attack for when loss values are available.
    """

    requires_fitting: bool = False

    def __init__(
        self,
        model_wrapper: TrueAndPredictedLabelModelWrapper,
        pertubator: GaussianNoisePerturbator[ScikitData | TorchData],
        num_queries: int = 25,
    ):
        super().__init__(model_wrapper)
        self.pertubator = pertubator
        self.num_queries = num_queries
        self._true_label_extractor = TrueLabelExtractor()
        self._predicted_label_extractor = PredictedLabelExtractor()

    def fit_mia(self, mia_dataset: MIADataset, dataloader_builder: DataloaderBuilder) -> None: ...

    def _perturbate(self, mia_dataset: MIADataset, dataloader_builder: DataloaderBuilder[ScikitData | TorchData]) -> PerturbationResult[ScikitData | TorchData]:

        results = (
            self.pertubator.perturbate(batch, self.num_queries)
            for batch in dataloader_builder(mia_dataset)
        )

        return PerturbationResult(
            variations=tuple(
                chain.from_iterable(result.variations for result in results)
            )
        )

    def _acquire_signals(self, mia_dataset: MIADataset, dataloader_builder: DataloaderBuilder[ScikitData | TorchData]) -> NoiseLabelOnlySignal:
        # TODO be more general to handle Torch Data and Scikit data in a dataloader context (so)
        true_labels = self._true_label_extractor.extract(self._model_wrapper, (mia_dataset.ds["x"], mia_dataset.ds["y"]))
        
        pertubated_data = self._perturbate(mia_dataset, dataloader_builder=dataloader_builder).variations
        
        predicted_labels: list[LabelSignal] = []
        for pertubated_dataset in pertubated_data:
            predicted_labels.append(
                self._predicted_label_extractor.extract(self._model_wrapper, pertubated_dataset)
                )
            
        return NoiseLabelOnlySignal(true_labels=true_labels, perturbated_pred_labels=tuple(predicted_labels))

    @staticmethod
    def compute_mia_score_from_signals(true_labels: LabelSignal, perturbated_pred_labels: tuple[LabelSignal, ...]) -> MIAScore:
        
        """
        The MIA score is defined as the empirical robustness of the predicted label
        under centered gaussian noise.
        The intuition is that training points are more robust than non-members.
        Reference : https://arxiv.org/pdf/2007.14321

        Parameters
        ----------

        true_labels: LabelSignal
            TODO
            
        perturbated_pred_labels: tuple[LabelSignal, ...]
            TODO

        Returns
        -------
        scores : np.ndarray
            A 1D array of mia scores containing the concatenated robustness score results per input
        """
        
        correct_counts = np.zeros_like(true_labels, dtype=int)
        
        for perturb_label in perturbated_pred_labels:
            assert len(true_labels) == len(perturb_label)
            correct_counts += perturb_label == true_labels
            
        return correct_counts / len(perturbated_pred_labels)
        