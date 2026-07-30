# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Perturbation for PyTorch & Sklearn classifiers."""

from abc import ABC

import torch

from paname.perturbators.base import AbstractPerturbator
from paname.typing import BatchT, ScikitBatch, TorchBatch


class GaussianNoisePerturbator(AbstractPerturbator[BatchT], ABC):
    """Abstract class for Gaussian Noise perturbators"""

    def __init__(self, std: float = 0.25, seed: int | None = None) -> None:
        super().__init__(seed)
        self.std = std


class ScikitGaussianNoisePerturbator(GaussianNoisePerturbator[ScikitBatch]):
    """Additive Gaussian noise perturbator for Scikit Datasets.

    Parameters
    ----------
    std : float
        Std of added gaussian noise.
    seed: int | None
        seed for reproducibility
    """

    def __init__(self, std: float = 0.25, seed: int | None = None):
        super().__init__(seed=seed, std=std)
        self._np_rn_generator = self._make_numpy_rn_generator(seed=self.seed)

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
        perturbed_batch : ScikitBatch
            Perturbed samples.
            The first array contains the perturbed features; the second array contains the labels.
        """

        x, y = batch

        # Generate Gaussian noise matching the shape of x
        noise = self._np_rn_generator.normal(loc=0.0, scale=self.std, size=x.shape)

        # Add noise to the features
        perturbed_x = x + noise

        # Preserve original data type (e.g., if x was float32, keep it float32)
        perturbed_x = perturbed_x.astype(x.dtype)

        # Return the perturbed features and the untouched labels
        return (perturbed_x, y)


class TorchGaussianNoisePerturbator(GaussianNoisePerturbator[TorchBatch]):
    """Additive Gaussian noise pertubator for Torch Datasets.

    Parameters
    ----------
    std : float
        Std of added gaussian noise.
    seed: int | None
        seed for reproducibility
    """

    def __init__(self, std: float = 0.25, seed: int | None = None):
        # TODO no device for now
        super().__init__(seed=seed, std=std)

    def perturb(self, batch: TorchBatch) -> TorchBatch:
        """Computes pertubation for each sample in the batch.

        Parameters
        ----------
        batch : TorchBatch tuple[Tensor, Tensor]
            Input samples on the (X, y) format.
            The first tensor contains the features; the second tensor contains the labels.

        Returns
        -------
        perturbed_batch : TorchBatch tuple[Tensor, Tensor]
            Perturbated samples on the (X, y) format.
            The first tensor contains the features; the second tensor contains the labels.

        Notes
        -----
        - The labels are not perturbed.
        """
        x, y = batch
        noise = torch.randn_like(x, generator=self._get_or_add_device_torch_rn_generator(x.device)) * self.std
        x = x + noise
        return (x, y)
