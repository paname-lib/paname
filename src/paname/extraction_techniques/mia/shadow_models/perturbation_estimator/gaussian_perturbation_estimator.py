# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

"""Signal extraction for PyTorch classifiers."""

import numpy as np
import torch

from paname.attacks.mia.utils.perturbation_estimator.base import PerturbationEstimator


TorchBatch = tuple[torch.Tensor, torch.Tensor]
ScikitBatch = tuple[np.ndarray, np.ndarray]
TorchBatchLabels = np.array


class TorchGaussianNoisePerturbator(PerturbationEstimator[TorchBatch]):
    """Additive Gaussian noise pertubator for Torch Datasets.

    Parameters
    ----------
    std : float
        Std of added gaussian noise
    """

    def __init__(self, std: float = 0.25):
        self.std = std
        # TODO no device for now

    def perturbate(self, batch: TorchBatch) -> TorchBatch:
        """Computes pertubation for each sample in the batch.

        Parameters
        ----------
        batch : tuple[Tensor, Tensor]
            Input samples.
            The first tensor contains the features; the second tensor contains the labels.
            Note that the labels are not used here.

        Returns
        -------
        perturbated_batch : tuple[Tensor, Tensor]
            Perturbated samples.
            The first tensor contains the features; the second tensor contains the labels.
            Note that the labels are not used here.
        """
        x, y = batch
        noise = torch.randn_like(x, device=x.device) * self.std
        x = x + noise
        return (x, y)


class ScikitGaussianNoisePerturbator(PerturbationEstimator[ScikitBatch]):
    """Additive Gaussian noise pertubator for Scikit Datasets.

    Parameters
    ----------
    std : float
        Std of added gaussian noise
    """

    def __init__(self, std: float = 0.25):
        self.std = std

    def perturbate(self, batch: ScikitBatch) -> ScikitBatch:
        """Computes pertubation for each sample in the batch.

        Parameters
        ----------
        batch : tuple[np.ndarray, np.ndarray]
            Input samples.
            The first tensor contains the features; the second tensor contains the labels.
            Note that the labels are not used here.

        Returns
        -------
        perturbated_batch : tuple[np.ndarray, np.ndarray]
            Perturbated samples.
            The first tensor contains the features; the second tensor contains the labels.
            Note
        """

        x, y = batch
        x = torch.Tensor(x)
        y = torch.Tensor(y)
        x, y = TorchGaussianNoisePerturbator().perturbate((x, y))
        x = x.numpy()
        y = y.numpy()
        return (x, y)
