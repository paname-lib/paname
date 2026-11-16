# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Gradient-based membership inference attacks."""

from typing import NamedTuple

import numpy as np

from paname.extraction_techniques.mia.base import SignalBasedAbstractMIA
from paname.io.dataset import DataloaderBuilder, PanameDataset
from paname.signal_extraction.extractors import LastLayerGradientExtractor
from paname.signal_extraction.model_wrappers.base import LossGradientModelWrapper
from paname.typing import DataT, MIAScore, ScalarSignal


class GradientSignals(NamedTuple):
    """Signals extracted by :class:`GradientMIA._acquire_signals`."""

    target_model_gradient_norm: ScalarSignal


class GradientMIA(SignalBasedAbstractMIA[LossGradientModelWrapper, DataT, GradientSignals]):
    r"""Membership Inference Attack (MIA) based on the gradient of the target model.

    This MIA assumes that members of the training set have lower gradient l2-norm values
    than non-members. Therefore, the negated gradient norm is used as the MIA score.

        **Overview**

    The attack computes the l2-norm of the gradient of the target model with respect to the
    last layer on a given sample and uses the negative gradient l2-norm as a membership score.
    A high score (close to zero) indicates a small gradient, suggesting the point is likely
    a member.

    .. note::
        **Reference:**
        Nasr, M., Shokri, R., & Houmansadr, A. (2019).
        *Comprehensive Privacy Analysis of Deep Learning: Passive and Active White-box Inference
        Attacks against Centralized and Federated Learning*.
        `IEEE S&P <https://arxiv.org/abs/1812.00910>`_

    **Mathematical Principle**

    Given a model :math:`f`, a sample :math:`x` with label :math:`y`, and a loss
    function :math:`\mathcal{L}`, the membership score :math:`S` is defined as:

    .. math::
       S(x, y) = -\lVert\nabla_{\theta_{last}}\mathcal{L}(f(x), y)\rVert_2

    The decision rule is a simple threshold :math:`\tau`:

    .. math::
       x \in D_{train} \iff S(x, y) > \tau

    **Threat Model**

    +-----------------------+-------------------------------------------------------+
    | Attribute             | Description                                           |
    +=======================+=======================================================+
    | **Knowledge**         | Black-box (gradient required)                         |
    +-----------------------+-------------------------------------------------------+
    | **Signal**            | Gradient norm                                         |
    +-----------------------+-------------------------------------------------------+
    | **Computation**       | Very Low (1 forward + backward pass)                  |
    +-----------------------+-------------------------------------------------------+
    | **Data Requirements** | None (No shadow models or population data)            |
    +-----------------------+-------------------------------------------------------+

    Parameters
    ----------

    model_wrapper:LossGradientModelWrapper
        The model wrapper capable of computing the gradient on a batch of data.
    """

    requires_fitting: bool = False

    _gradient_extractor = LastLayerGradientExtractor()

    def fit_mia(self, mia_dataset: PanameDataset, dataloader_builder: DataloaderBuilder[DataT]) -> None: ...

    def _acquire_signals(
        self, mia_dataset: PanameDataset, dataloader_builder: DataloaderBuilder[DataT]
    ) -> GradientSignals:
        """Acquire the gradient signals of the target model on the audited dataset.

        Parameters
        ----------
        mia_dataset : PanameDataset
            The dataset to compute the membership scores on.
        dataloader_builder : DataloaderBuilder[BatchT]
            A callable that returns an iterable dataloader over the dataset.

        Returns
        -------
        signals : GradientSignals
            A NamedTuple holding the per-sample target-model gradient norm, as extracted by
            :class:`~paname.signal_extraction.extractors.LastLayerGradientExtractor`.
            Shape of target_model_gradient_norm: (n_samples,).
        """
        gradient_norm = []
        for batch in dataloader_builder(mia_dataset):
            gradient = self._gradient_extractor.extract(self._model_wrapper, batch)
            # (batch_size, n_classes, n_hidden + 1)
            gradient_norm.append(np.linalg.norm(gradient.reshape(len(gradient), -1), axis=1))
        return GradientSignals(target_model_gradient_norm=np.concat(gradient_norm))

    def _score_signals(self, signals: GradientSignals) -> MIAScore:
        return self.compute_mia_score_from_signals(target_model_gradient_norm=signals.target_model_gradient_norm)

    @staticmethod
    def compute_mia_score_from_signals(target_model_gradient_norm: ScalarSignal) -> MIAScore:  # pylint: disable=arguments-differ
        """Compute the MIA score from a precomputed gradient norm signal.

        The MIA score is the opposite of the gradient norm, so that higher scores indicate a
        higher likelihood of membership.

        Parameters
        ----------
        target_model_gradient_norm : ScalarSignal
            Gradient norm of the target model on the audited samples, as extracted by
            :class:`~paname.signal_extraction.extractors.LastLayerGradientExtractor`.
            Shape: (n_samples,).

        Returns
        -------
        mia_scores : np.ndarray
            A 1D array of MIA scores (negated gradient norm). Shape: (n_samples,).
        """
        return -target_model_gradient_norm
