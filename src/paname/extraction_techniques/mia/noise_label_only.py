# SPDX-FileCopyrightText: 2026 PANAME Consortium (ANSSI, CNIL, Inria and PEReN)
#
# SPDX-License-Identifier: MIT

"""Label-only MIAs based on resistance of label to random noise."""

from typing import NamedTuple, cast

import numpy as np

from paname.extraction_techniques.mia.base import SignalBasedAbstractMIA
from paname.io.dataset import DataloaderBuilder, PanameDataset
from paname.perturbators.gaussian import GaussianNoisePerturbator, SklearnGaussianNoisePerturbator
from paname.signal_extraction.extractors import PredictedLabelExtractor, TrueLabelExtractor
from paname.signal_extraction.model_wrappers.base import TrueAndPredictedLabelModelWrapper
from paname.typing import LabelSignal, MIAScore, SklearnData, TorchData


class NoiseLabelOnlySignal(NamedTuple):
    """Signals extracted by :class:`NoiseLabelOnlyMIA._acquire_signals`."""

    true_labels: LabelSignal
    perturbated_pred_labels: tuple[LabelSignal, ...]


class NoiseLabelOnlyMIA(SignalBasedAbstractMIA[TrueAndPredictedLabelModelWrapper, SklearnData | TorchData]):
    r"""
    Label-Only Robustness Membership Inference Attack.

    This extraction technique is designed for strictly black-box scenarios where the adversary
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
        Choquette-Choo, C. A., Tramer, F., Carlini, N., & Papernot, N. (2021).
        *Label-Only Membership Inference Attacks*. ICML.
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
    perturbator : GaussianNoisePerturbator or None, default=None
        The component responsible for applying noise (e.g., Gaussian,
        adversarial) to the input batches. Defaults to a
        :class:`~paname.perturbators.gaussian.SklearnGaussianNoisePerturbator`
        which is suited to ``SklearnBatch`` inputs.
    num_perturb : int, default=25
        The number of perturbed versions to generate per sample. Increasing
        this improves the statistical estimate of robustness but increases
        computational cost.
    seed : int or None, default=None
        Seed applied to the perturbation estimator. When provided, it takes
        precedence over the estimator's existing seed.

    See Also
    --------
    :class:`paname.extraction_techniques.mia.loss.LossMIA`
        A simpler technique for when loss values are available.
    """

    requires_fitting: bool = False

    def __init__(
        self,
        model_wrapper: TrueAndPredictedLabelModelWrapper,
        perturbator: GaussianNoisePerturbator[SklearnData | TorchData] | None = None,
        num_perturb: int = 25,
        seed: int | None = None,
    ):
        super().__init__(model_wrapper)
        if perturbator is None:
            # Default to the sklearn perturbator, which expects ``SklearnBatch``
            # inputs (matches the sklearn classifier use cases).
            perturbator = cast(GaussianNoisePerturbator[SklearnData | TorchData], SklearnGaussianNoisePerturbator())
        if seed is not None:
            perturbator.reset_seed(seed)
        self.seed = perturbator.seed
        self.perturbator = perturbator
        self.num_perturb = num_perturb
        self._true_label_extractor = TrueLabelExtractor()
        self._predicted_label_extractor = PredictedLabelExtractor()

    def fit_mia(self, mia_dataset: PanameDataset, dataloader_builder: DataloaderBuilder) -> None:
        """No-op: :class:`NoiseLabelOnlyMIA` is reference-free and requires no calibration."""

    def _acquire_signals(
        self, mia_dataset: PanameDataset, dataloader_builder: DataloaderBuilder[SklearnData | TorchData]
    ) -> NoiseLabelOnlySignal:
        """Acquire the true labels and the predicted labels under each noise perturbation.

        Parameters
        ----------
        mia_dataset : PanameDataset
            The dataset to compute the membership scores on.
        dataloader_builder : DataloaderBuilder[SklearnData | TorchData]
            A callable returning an iterable of ``(x, y)`` batches.

        Returns
        -------
        signals : NoiseLabelOnlySignal
            The true labels plus one predicted-label array per perturbation,
            each aligned with ``true_labels`` (same sample ordering).
        """
        true_label_batches: list[LabelSignal] = []
        per_perturbation_pred_batches: list[list[LabelSignal]] = [[] for _ in range(self.num_perturb)]

        with self._model_wrapper.eval() as model:
            for batch in dataloader_builder(mia_dataset):
                true_label_batches.append(self._true_label_extractor.extract(model, batch))

                pertubations = self.perturbator.perturbate(batch, self.num_perturb).perturbations
                for pertubation_idx, pertubation in enumerate(pertubations):
                    per_perturbation_pred_batches[pertubation_idx].append(
                        self._predicted_label_extractor.extract(model, pertubation)
                    )

        return NoiseLabelOnlySignal(
            true_labels=np.concatenate(true_label_batches),
            perturbated_pred_labels=tuple(
                np.concatenate(per_perturbation_pred_batches[perturbation_idx])
                for perturbation_idx in range(self.num_perturb)
            ),
        )

    @staticmethod
    def compute_mia_score_from_signals(  # pylint: disable=arguments-differ
        true_labels: LabelSignal, perturbated_pred_labels: tuple[LabelSignal, ...]
    ) -> MIAScore:
        """
        The MIA score is defined as the empirical robustness of the predicted label
        under centered gaussian noise.
        The intuition is that training points are more robust than non-members.

        Parameters
        ----------
        true_labels : LabelSignal
            1D array of ground-truth labels, one per sample. Its length defines
            the number of samples and must match each of the perturbed label
            arrays.

        perturbated_pred_labels : tuple[LabelSignal, ...]
            One 1D array of predicted labels per perturbation (i.e. N arrays in
            total). Each array holds the model's predicted label for every
            sample under a given perturbation and must be aligned with
            ``true_labels``.

        Returns
        -------
        scores : MIAScore
            A 1D array of MIA scores, one per sample.
        """

        correct_counts = np.zeros_like(true_labels, dtype=int)

        for index, perturb_label in enumerate(perturbated_pred_labels):
            if len(true_labels) != len(perturb_label):
                raise ValueError(
                    f"true_labels contains {len(true_labels)} samples but perturbation #{index} "
                    f"contains {len(perturb_label)} predicted labels. Every perturbed predicted "
                    "label array must hold exactly one predicted label per sample, aligned with "
                    "true_labels (same sample ordering)."
                )
            correct_counts += perturb_label == true_labels

        return correct_counts / len(perturbated_pred_labels)
