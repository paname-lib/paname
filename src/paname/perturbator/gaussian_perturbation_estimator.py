# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Perturbation for PyTorch & Sklearn classifiers."""

import numpy as np
import torch

from paname.perturbator.base import PerturbationEstimator


TorchBatch = tuple[torch.Tensor, torch.Tensor]
ScikitBatch = tuple[np.ndarray, np.ndarray]
TorchBatchLabels = np.ndarray


class TorchGaussianNoisePerturbator(PerturbationEstimator[TorchBatch]):
    """Additive Gaussian noise pertubator for Torch Datasets.

    Parameters
    ----------
    std : float
        Std of added gaussian noise.
    """

    def __init__(self, std: float = 0.25):
        self.std = std
        # TODO no device for now
        # TODO add seed ?

    def perturb(self, batch: TorchBatch) -> TorchBatch:
        """Computes pertubation for each sample in the batch.

        Parameters
        ----------
        batch : tuple[Tensor, Tensor]
            Input samples on the (X, y) format.
            The first tensor contains the features; the second tensor contains the labels.

        Returns
        -------
        perturbed_batch : tuple[Tensor, Tensor]
            Perturbated samples on the (X, y) format.
            The first tensor contains the features; the second tensor contains the labels.

        Notes
        -----
        - The labels are not perturbed.
        """
        x, y = batch
        noise = torch.randn_like(x, device=x.device) * self.std
        x = x + noise
        return (x, y)


class SklearnGaussianNoisePerturbator(PerturbationEstimator[ScikitBatch]):
    """Additive Gaussian noise perturbator for Scikit Datasets.

    Parameters
    ----------
    std : float
        Std of added gaussian noise
    """

    def __init__(self, std: float = 0.25):
        self.std = std
        # TODO add seed ?

    def perturb(self, batch: ScikitBatch) -> ScikitBatch:
        """Computes perturbation for each sample in the batch.

        Parameters
        ----------
        batch : tuple[np.ndarray, np.ndarray]
            Input samples.
            The first array contains the features; the second array contains the labels.
            Note that the labels are not used here.

        Returns
        -------
        perturbed_batch : tuple[np.ndarray, np.ndarray]
            Perturbed samples.
            The first array contains the perturbed features; the second array contains the labels.
        """

        x, y = batch

        # Generate Gaussian noise matching the shape of x
        noise = np.random.normal(loc=0.0, scale=self.std, size=x.shape)

        # Add noise to the features
        perturbed_x = x + noise

        # Preserve original data type (e.g., if x was float32, keep it float32)
        perturbed_x = perturbed_x.astype(x.dtype)

        # Return the perturbed features and the untouched labels
        return (perturbed_x, y)
