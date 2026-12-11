# SPDX-FileCopyrightText: 2026 PANAME Consortium (ANSSI, CNIL, Inria and PEReN)
#
# SPDX-License-Identifier: MIT

"""Reference-based Membership Inference Attack using Loss (or any per-sample scalar signal)."""

import logging
from typing import NamedTuple

import numpy as np

from paname.extraction_techniques.mia.base import SignalBasedAbstractMIA
from paname.io.dataset import DataloaderBuilder, PanameDataset
from paname.signal_extraction.extractors import LossExtractor, SignalExtractor
from paname.typing import DataT, MIAScore, ModelWrapperT, ScalarSignal


logger = logging.getLogger(__name__)


class ReferenceBasedSignals(NamedTuple):
    """Signals extracted by :class:`ReferenceBasedMIA._acquire_signals`.

    Fields are named after the default signal (the loss), but hold whatever
    scalar signal the ``signal_extractor`` of the MIA produces.
    """

    target_model_signal: ScalarSignal
    reference_model_signal: ScalarSignal


class ReferenceBasedMIA(SignalBasedAbstractMIA[ModelWrapperT, DataT]):
    r"""
    Reference-based Membership Inference Attack (Difficulty Calibration).

    This extraction technique improves upon the standard :class:`~paname.extraction_techniques.mia.loss_mia.LossMIA`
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

    The loss can be replaced by any per-sample scalar signal that is lower on
    members, through the ``signal_extractor`` parameter. For instance, the energy
    of a masked language model gives the likelihood ratio attack of Mireshghallah
    et al. (2022), *Quantifying Privacy Risks of Masked Language Models Using
    Membership Inference Attacks*, `EMNLP 2022 <https://aclanthology.org/2022.emnlp-main.570>`_.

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
    model_wrapper : ModelWrapperT
        The wrapper for the target model being audited. Its capabilities must match
        the requirements of the ``signal_extractor``.
    reference_model_wrapper : ModelWrapperT
        The wrapper for the reference model. This model should ideally be trained
        on the same distribution as the target model but on a disjoint set of samples.
    signal_extractor : SignalExtractor or None, default=None
        The per-sample scalar signal compared between the two models. Lower values
        are expected on members. If ``None``, the loss is used
        (:class:`~paname.signal_extraction.extractors.LossExtractor`).

    See Also
    --------
    :class:`paname.extraction_techniques.mia.loss_mia.LossMIA`
        The uncalibrated version of this technique.

    Notes
    -----
    Typically the reference model is a pre-trained model. It may be an open-source alternative, close to the target
    model (architecture, ...), ideally differing only in the training data used. If it needs to be fitted,
    we consider this is use-case dependant, and thus outside the scope of Paname.
    See SPV-MIA for a concrete MIA example (https://arxiv.org/abs/2311.06062).
    """

    requires_fitting: bool = False

    def __init__(
        self,
        model_wrapper: ModelWrapperT,
        reference_model_wrapper: ModelWrapperT,
        signal_extractor: SignalExtractor | None = None,
    ):
        super().__init__(model_wrapper)
        logger.warning("You instantiated a second model wrapper, for LLMs it can sometimes lead to OOM errors")
        self._reference_model_wrapper = reference_model_wrapper
        self._signal_extractor: SignalExtractor = signal_extractor if signal_extractor is not None else LossExtractor()

    def fit_mia(self, mia_dataset: PanameDataset, dataloader_builder: DataloaderBuilder[DataT]) -> None:
        """
        No-op for ReferenceBasedMIA, we assume a relevant reference model is provided by the user.
        """
        ...

    def _acquire_signals(
        self, mia_dataset: PanameDataset, dataloader_builder: DataloaderBuilder[DataT]
    ) -> ReferenceBasedSignals:
        """Acquire the signals of both the target and reference models on the audited dataset.

        Parameters
        ----------
        mia_dataset : PanameDataset
            The dataset to compute the membership scores on.
        dataloader_builder : DataloaderBuilder[DataT]
            A callable that returns an iterable dataloader over the dataset.

        Returns
        -------
        signals : ReferenceBasedSignals
            A NamedTuple holding:

            - `target_model_signal`: signal of the audited target model on the audited samples, as
              extracted by the ``signal_extractor`` (the loss by default).
              Shape: `(n_samples,)`.
            - `reference_model_signal`: same signal for the reference model on the same samples.
              Shape: `(n_samples,)`.
        """
        with self._model_wrapper.eval() as model:
            target_signal = [self._signal_extractor.extract(model, batch) for batch in dataloader_builder(mia_dataset)]
        with self._reference_model_wrapper.eval() as reference_model:
            reference_signal = [
                self._signal_extractor.extract(reference_model, batch) for batch in dataloader_builder(mia_dataset)
            ]

        return ReferenceBasedSignals(
            target_model_signal=np.concat(target_signal).astype(np.float64),
            reference_model_signal=np.concat(reference_signal).astype(np.float64),
        )

    @staticmethod
    def compute_mia_score_from_signals(
        target_model_signal: ScalarSignal, reference_model_signal: ScalarSignal
    ) -> MIAScore:  # pylint: disable=arguments-differ
        """Compute the reference-based MIA score from precomputed losses (or other scalar signals).

        The MIA score per sample is `Loss(Reference) - Loss(Target)`. Members are expected
        to have a lower loss on the target model than on the reference model, yielding a high
        positive MIA score.

        Parameters
        ----------
        target_model_signal : ScalarSignal
            Loss (or other scalar signal) of the audited target model on the audited samples.
            Shape: `(n_samples,)`.
        reference_model_signal : ScalarSignal
            Same signal for the reference model on the same samples. Shape: `(n_samples,)`.

        Returns
        -------
        mia_scores : np.ndarray
            A 1D array of MIA scores (signal difference). Shape: `(n_samples,)`.
        """
        assert len(reference_model_signal) == len(target_model_signal)
        return reference_model_signal - target_model_signal
