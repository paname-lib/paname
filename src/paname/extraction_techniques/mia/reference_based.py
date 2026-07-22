# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Reference-based Membership Inference Attack using Loss."""

import logging

from paname.extraction_techniques.mia.base import AbstractMIA
from paname.io.dataset import DataloaderBuilder, MIADataset
from paname.signal_extraction.extractors import LossExtractor
from paname.signal_extraction.model_wrappers.base import LossModelWrapper
from paname.typing import BatchT, MIAScore, ScalarSignalBatch


logger = logging.getLogger(name="paname")

# Concretely-typed singleton: shared between signal_requirements (declarative contract) and
# compute_batch_mia_score (live path), so .extract() keeps its precise return type.
_LOSS_EXTRACTOR = LossExtractor()


class ReferenceBasedMIA(AbstractMIA[LossModelWrapper, BatchT]):
    r"""
    Reference-based Membership Inference Attack (Difficulty Calibration).

    This attack improves upon the standard :class:`~paname.extraction_techniques.mia.loss_mia.LossMIA`
    by calibrating the loss of the target model against a reference model. It is
    designed to distinguish between samples that have low loss because they were
    in the training set and samples that have low loss simply because they are
    "easy" for any model to predict.

    **Overview**

    The core idea is that some data points are naturally "easy" (low loss on all
    models) while others are "hard" (high loss on all models). By subtracting the
    loss of a reference model (trained on a similar but disjoint dataset) from
    the loss of the target model, we isolate the "membership signal."

    .. note::
        **Reference:**
        Watson, L., Guo, C., Graham, C., & Sablayrolles, A. (2021).
        *On the Importance of Difficulty Calibration in Membership Inference*.
        `arXiv:2111.08440 <https://arxiv.org/pdf/2111.08440>`_

    **Mathematical Principle**

    Given a target model :math:`f_{target}`, a reference model :math:`f_{ref}`,
    and a sample :math:`(x, y)`, the membership score :math:`S` is:

    .. math::
       S(x, y) = \mathcal{L}(f_{ref}(x), y) - \mathcal{L}(f_{target}(x), y)

    - A **high positive score** suggests the target model has "memorized" the
      point much better than a general model would.
    - A **score near zero** suggests the point's loss is consistent with the
      model's general performance on that type of data.

    **Threat Model**

    +-----------------------+-------------------------------------------------------+
    | Attribute             | Description                                           |
    +=======================+=======================================================+
    | **Knowledge**         | Black-box (Loss)                                      |
    +-----------------------+-------------------------------------------------------+
    | **Signal**            | Scalar Loss Gap                                       |
    +-----------------------+-------------------------------------------------------+
    | **Computation**       | Low (2 inference passes: Target and Reference)        |
    +-----------------------+-------------------------------------------------------+
    | **Data Requirements** | Requires a Reference Model trained on similar data    |
    +-----------------------+-------------------------------------------------------+

    Parameters
    ----------
    model_wrapper : LossModelWrapper
        The wrapper for the target model being audited.
    reference_model_wrapper : LossModelWrapper
        The wrapper for the reference model. This model should ideally be trained
        on the same distribution as the target model but on a disjoint set of samples.

    See Also
    --------
    :class:`paname.extraction_techniques.mia.loss_mia.LossMIA`
        The uncalibrated version of this attack.

    Notes
    -----
    Typically the reference model is a pre-trained model. It may be an open-source alternative, close to the target
    model (architecture, ...), ideally differing only in the training data used. If it needs to be fitted,
    we consider this is use-case dependant, and thus outside the scope of Paname.
    See SPV-MIA for a concrete MIA example (https://arxiv.org/abs/2311.06062).
    """

    requires_fitting: bool = False

    # Same extractor applied to two different models: the audited target model for target_loss,
    # the reference model for reference_loss. The model role is encoded in the key name for now.
    signal_requirements = {"target_loss": _LOSS_EXTRACTOR, "reference_loss": _LOSS_EXTRACTOR}

    def __init__(self, model_wrapper: LossModelWrapper, reference_model_wrapper: LossModelWrapper):
        super().__init__(model_wrapper)
        logger.warning("You instantiated a second model wrapper, for LLMs it can sometimes lead to OOM errors")
        self.reference_model_wrapper = reference_model_wrapper

    def fit_mia(self, mia_dataset: MIADataset, dataloader_builder: DataloaderBuilder[BatchT]) -> None:
        """
        No-op for ReferenceBasedMIA, we assume a relevant reference model is provided by the user.
        """
        ...

    @staticmethod
    def compute_mia_score_from_signals(target_loss: ScalarSignalBatch, reference_loss: ScalarSignalBatch) -> MIAScore:
        """Compute the reference-based MIA score from precomputed losses.

        The MIA score per sample is ``Loss(Reference) - Loss(Target)``. Members are expected
        to have a lower loss on the target model than on the reference model, yielding a high
        positive MIA score.

        Parameters
        ----------
        target_loss : ScalarSignalBatch
            Loss of the audited target model on the audited samples. Shape: ``(n_samples,)``.
        reference_loss : ScalarSignalBatch
            Loss of the reference model on the same samples. Shape: ``(n_samples,)``.

        Returns
        -------
        mia_scores : np.ndarray
            A 1D array of MIA scores (loss difference). Shape: ``(n_samples,)``.
        """
        return reference_loss - target_loss

    def compute_batch_mia_score(self, batch: BatchT) -> MIAScore:
        """Compute the reference-based MIA score using Loss.

        Parameters
        ----------
        batch : BatchT
            The batch of data to evaluate.

        Returns
        -------
        batch_scores : np.ndarray
            A 1D array of MIA scores per input in the batch.
        """

        target_losses = _LOSS_EXTRACTOR.extract(self._model_wrapper, batch)
        reference_losses = _LOSS_EXTRACTOR.extract(self.reference_model_wrapper, batch)

        return self.compute_mia_score_from_signals(target_losses, reference_losses)
