# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Loss-based membership inference attacks."""

from typing import NamedTuple

import numpy as np

from paname.extraction_techniques.mia.base import SignalBasedAbstractMIA
from paname.io.dataset import DataloaderBuilder, PanameDataset
from paname.signal_extraction.extractors import LossExtractor
from paname.signal_extraction.model_wrappers.base import LossModelWrapper
from paname.typing import DataT, MIAScore, ScalarSignal


class LossSignals(NamedTuple):
    """Signals extracted by :class:`LossMIA._acquire_signals`."""

    target_model_loss: ScalarSignal


class LossMIA(SignalBasedAbstractMIA[LossModelWrapper, DataT, LossSignals]):
    r"""Membership Inference Attack (MIA) based on the loss of the target model.

    This MIA assumes that members of the training set have lower loss values
    than non-members. Therefore, the negated loss is used as the MIA score.

        **Overview**

    The attack computes the loss of the target model on a given sample and uses the
    negative loss as a membership score. A high score (close to zero) indicates a
    low loss, suggesting the point is likely a member.

    .. note::
        **Reference:**
        Yeom, S., Giacomelli, I., Fredrikson, M., & Jha, S. (2018).
        *Privacy Risk in Machine Learning: Analyzing the Connection to Overfitting*.
        `IEEE CSF <https://ieeexplore.ieee.org/document/8429311>`_

    **Mathematical Principle**

    Given a model :math:`f`, a sample :math:`x` with label :math:`y`, and a loss
    function :math:`\mathcal{L}`, the membership score :math:`S` is defined as:

    .. math::
       S(x, y) = -\mathcal{L}(f(x), y)

    The decision rule is a simple threshold :math:`\tau`:

    .. math::
       x \in D_{train} \iff S(x, y) > \tau

    **Threat Model**

    +-----------------------+-------------------------------------------------------+
    | Attribute             | Description                                           |
    +=======================+=======================================================+
    | **Knowledge**         | Black-box (Loss or Logits required)                   |
    +-----------------------+-------------------------------------------------------+
    | **Signal**            | Scalar Loss                                           |
    +-----------------------+-------------------------------------------------------+
    | **Computation**       | Very Low (1 inference pass)                           |
    +-----------------------+-------------------------------------------------------+
    | **Data Requirements** | None (No shadow models or population data)            |
    +-----------------------+-------------------------------------------------------+

    Parameters
    ----------

    model_wrapper:LossModelWrapper
        The model wrapper capable of computing the loss on a batch of data.
    """

    requires_fitting: bool = False

    _loss_extractor = LossExtractor()

    def fit_mia(self, mia_dataset: PanameDataset, dataloader_builder: DataloaderBuilder[DataT]) -> None: ...

    def _acquire_signals(self, mia_dataset: PanameDataset, dataloader_builder: DataloaderBuilder[DataT]) -> LossSignals:
        """Acquire the loss signals of the target model on the audited dataset.

        Parameters
        ----------
        mia_dataset : PanameDataset
            The dataset to compute the membership scores on.
        dataloader_builder : DataloaderBuilder[BatchT]
            A callable that returns an iterable dataloader over the dataset.

        Returns
        -------
        signals : LossSignals
            A NamedTuple holding the per-sample target-model loss, as extracted by
            :class:`~paname.signal_extraction.extractors.LossExtractor`.
            Shape of target_model_loss: (n_samples,).
        """
        loss = [self._loss_extractor.extract(self._model_wrapper, batch) for batch in dataloader_builder(mia_dataset)]

        return LossSignals(target_model_loss=np.concat(loss))

    def _score_signals(self, signals: LossSignals) -> MIAScore:
        return self.compute_mia_score_from_signals(target_model_loss=signals.target_model_loss)

    @staticmethod
    def compute_mia_score_from_signals(target_model_loss: ScalarSignal) -> MIAScore:  # pylint: disable=arguments-differ
        """Compute the MIA score from a precomputed loss signal.

        The MIA score is the opposite of the loss, so that higher scores indicate a
        higher likelihood of membership.

        Parameters
        ----------
        target_model_loss : ScalarSignal
            Loss of the target model on the audited samples, as extracted by
            :class:`~paname.signal_extraction.extractors.LossExtractor`.
            Shape: (n_samples,).

        Returns
        -------
        mia_scores : np.ndarray
            A 1D array of MIA scores (negated loss). Shape: (n_samples,).
        """
        return -target_model_loss
