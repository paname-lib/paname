# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Loss-based membership inference attacks."""

from typing import TypeVar

import numpy as np

from paname.extraction_techniques.mia.base import AbstractMIA
from paname.io.dataset import DataloaderBuilder, MIADataset
from paname.signal_extraction.extractors import LossExtractor
from paname.signal_extraction.model_wrappers.base import LossModelWrapper
from paname.signal_extraction.signal_spec import SignalSpec

BatchT = TypeVar("BatchT")
MIAScore = np.ndarray


class LossMIA(AbstractMIA[LossModelWrapper, BatchT]):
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

    signal_requirements = {"loss": SignalSpec(LossExtractor())}

    def fit_mia(self, mia_dataset: MIADataset, dataloader_builder: DataloaderBuilder[BatchT]) -> None: ...

    @staticmethod
    def compute_mia_score_from_signals(loss: np.ndarray) -> MIAScore:
        """Compute the MIA score from a precomputed loss signal.

        Parameters
        ----------

        loss : np.ndarray
            Loss of the target model on the audited samples, as extracted by
            :class:`~paname.signal_extraction.extractors.LossExtractor`.
            Shape: `(n_samples,)`.

        Returns
        -------

        mia_scores : np.ndarray
            A 1D array of MIA scores (negated loss). Shape: `(n_samples,)`.
        """

        return -loss

    def compute_batch_mia_score(self, batch: BatchT) -> MIAScore:
        """Compute the MIA score for a batch of data.

        The MIA score is defined as the opposite of the loss, so that higher scores
        indicate a higher likelihood of membership.

        Parameters
        ----------

        batch : BatchT
            The batch of data to evaluate.

        Returns
        -------

        batch_scores : np.ndarray
            A 1D array of MIA scores for the batch.
            Shape: `(n_samples,)`.
        """

        loss_extractor = self.signal_requirements["loss"].extractor
        loss_batch = loss_extractor.extract(self._model_wrapper, batch)
        return self.compute_mia_score_from_signals(loss_batch)
