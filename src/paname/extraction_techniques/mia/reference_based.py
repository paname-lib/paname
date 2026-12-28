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

    Holds the per-sample scalar signals produced by the MIA's ``signal_extractor``
    (the per-sample loss by default) on the target and reference models.
    """

    target_model_signal: ScalarSignal
    reference_model_signal: ScalarSignal


class ReferenceBasedMIA(SignalBasedAbstractMIA[ModelWrapperT, DataT]):
    r"""
    Reference-based Membership Inference Attack (Difficulty Calibration).

    This extraction technique calibrates **any per-sample scalar signal** of the
    target model against a reference model (generalizing
    :class:`~paname.extraction_techniques.mia.loss.LossMIA` when the default loss
    signal is used). It is designed to distinguish between samples that obtain a
    favorable signal because they were in the training set and samples that are
    simply "easy" for any model to predict.

    While the per-sample loss (:class:`~paname.signal_extraction.extractors.LossExtractor`)
    is used by default, this class is **signal-agnostic**: any
    :class:`~paname.signal_extraction.extractors.SignalExtractor` producing a 1D
    per-sample scalar signal can be passed via ``signal_extractor``.

    **Overview**

    The core idea is that some data points naturally have a low signal on both
    models (they are "easy"), while others have a high signal (they are "hard").
    By subtracting the target model's signal from the reference model's signal
    (trained on a similar but disjoint dataset), we isolate the "membership signal."

    .. note::
        **Reference:**
        Watson, L., Guo, C., Graham, C., & Sablayrolles, A. (2021).
        *On the Importance of Difficulty Calibration in Membership Inference*.
        `arXiv:2111.08440 <https://arxiv.org/pdf/2111.08440>`_

    **Mathematical Principle**

    Given a target model :math:`f_{target}`, a reference model :math:`f_{ref}`,
    a per-sample scalar signal :math:`g` extracted by ``signal_extractor``, and a
    sample :math:`x` (with its label :math:`y` if required by :math:`g`), the
    membership score :math:`S` is:

    .. math::
       S(x) = g(f_{ref}, x) - g(f_{target}, x)

    - A **high positive score** suggests the target model has "memorized" the
      point much better than a general model would.
    - A **score near zero** suggests the point's signal is consistent with the
      model's general performance on that type of data.

    **Compatible Signals**

    Any :class:`~paname.signal_extraction.extractors.SignalExtractor` whose
    ``extract(model_wrapper, batch)`` method returns a 1D per-sample scalar array
    (:data:`~paname.typing.ScalarSignalBatch`, shape ``(batch_size,)``) is
    compatible, as long as both ``model_wrapper`` and ``reference_model_wrapper``
    implement the protocol required by that extractor. Because the score is
    ``reference_signal - target_signal``, the signal should take **lower values on
    members** than on non-members (if your signal is higher on members, negate it
    in the extractor).

    Examples of compatible signals:

    - **Loss (default)**: with ``signal_extractor=None``,
      :class:`~paname.signal_extraction.extractors.LossExtractor` is used,
      recovering loss-based difficulty calibration (Watson et al., 2021).
    - **Masked-LM energy**: passing
      :class:`~paname.signal_extraction.extractors.MaskedLMEnergyExtractor` gives
      the likelihood-ratio attack of Mireshghallah et al. (2022), *Quantifying
      Privacy Risks of Masked Language Models Using Membership Inference Attacks*,
      `EMNLP 2022 <https://aclanthology.org/2022.emnlp-main.570>`_.
    - **Custom scalar signals**: any user-defined
      :class:`~paname.signal_extraction.extractors.SignalExtractor` returning one
      scalar per sample.

    **Threat Model**

    +-----------------------+---------------------------------------------------------------+
    | Attribute             | Description                                                   |
    +=======================+===============================================================+
    | **Knowledge**         | Depends on ``signal_extractor`` (default: Black-box loss)     |
    +-----------------------+---------------------------------------------------------------+
    | **Signal**            | Any per-sample scalar signal gap (default: Loss)              |
    +-----------------------+---------------------------------------------------------------+
    | **Computation**       | Extractor-dependent (loss: 2 inference passes)                |
    +-----------------------+---------------------------------------------------------------+
    | **Data Requirements** | Requires a Reference Model trained on similar data            |
    +-----------------------+---------------------------------------------------------------+

    Parameters
    ----------
    model_wrapper : ModelWrapperT
        The wrapper for the target model being audited. Its capabilities must match
        the protocol required by ``signal_extractor`` (default:
        :class:`~paname.signal_extraction.model_wrappers.base.LossModelWrapper`).
    reference_model_wrapper : ModelWrapperT
        The wrapper for the reference model (same capability requirements as
        ``model_wrapper``). This model should ideally be trained on the same
        distribution as the target model but on a disjoint set of samples.
    signal_extractor : SignalExtractor or None, default=None
        Any :class:`~paname.signal_extraction.extractors.SignalExtractor` producing
        a 1D per-sample scalar signal of shape ``(batch_size,)`` where lower values
        are expected on members. If ``None``, the per-sample loss is used
        (:class:`~paname.signal_extraction.extractors.LossExtractor`).

    See Also
    --------
    :class:`paname.extraction_techniques.mia.loss.LossMIA`
        The uncalibrated loss-based version of this technique.
    :class:`paname.signal_extraction.extractors.SignalExtractor`
        Base interface for plugging any custom per-sample scalar signal.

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
        """Compute the reference-based MIA score from precomputed scalar signals.

        The MIA score per sample is ``reference_model_signal - target_model_signal``.
        Members are expected to have a lower signal value (e.g. lower loss) on the
        target model than on the reference model, yielding a high positive MIA score.

        Parameters
        ----------
        target_model_signal : ScalarSignal
            Per-sample scalar signal (loss by default) of the audited target model on
            the audited samples. Shape: ``(n_samples,)``.
        reference_model_signal : ScalarSignal
            Same signal for the reference model on the same samples. Shape: ``(n_samples,)``.

        Returns
        -------
        mia_scores : np.ndarray
            A 1D array of MIA scores (signal difference). Shape: ``(n_samples,)``.
        """
        assert len(reference_model_signal) == len(target_model_signal)
        return reference_model_signal - target_model_signal
