# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Perturbation for PyTorch & Sklearn classifiers."""

from abc import ABC

import torch

from paname.perturbators.base import AbstractPerturbator, PerturbationResult
from paname.typing import DataT, SklearnData, TorchData


class GaussianNoisePerturbator(AbstractPerturbator[DataT], ABC):
    """Abstract class for Gaussian Noise perturbators"""

    def __init__(self, std: float = 0.25, seed: int | None = None) -> None:
        super().__init__(seed)
        self.std = std


class SklearnGaussianNoisePerturbator(GaussianNoisePerturbator[SklearnData]):
    """Additive Gaussian noise perturbator for Sklearn Datasets.

    Parameters
    ----------
    std : float
        Std of added gaussian noise.
    seed: int | None
        seed for reproducibility
    """

    def __init__(self, std: float = 0.25, seed: int | None = None):
        super().__init__(seed=seed, std=std)

    def perturbate(self, data: SklearnData, num_perturb: int = 1) -> PerturbationResult[SklearnData]:  # pylint: disable=arguments-differ
        """Computes perturbation for each sample in the batch.

        Parameters
        ----------
        data : SklearnData, i.e. tuple[np.ndarray, np.ndarray]
            Input samples.
            The first array contains the features; the second array contains the labels.
            Note that the labels are not used here.
        num_perturb: int
            Number of perturbations to generate.

        Returns
        -------
        PerturbationResult[SklearnData]
            ``perturbations`` is a list of perturbed datasets of length ``num_perturb``.
        """
        x, y = data
        perturbations = []

        for _ in range(num_perturb):
            # Generate a new sample of Gaussian noise, perturb variant shape
            noise = self._np_rn_generator.normal(loc=0.0, scale=self.std, size=x.shape)
            perturbed_x = (x + noise).astype(x.dtype)
            perturbations.append((perturbed_x, y))

        return PerturbationResult(perturbations=tuple(perturbations))


class TorchGaussianNoisePerturbator(GaussianNoisePerturbator[TorchData]):
    """Additive Gaussian noise perturbator for Torch Datasets.

    Parameters
    ----------
    std : float
        Std of added gaussian noise.
    seed: int | None
        seed for reproducibility
    """

    def __init__(self, std: float = 0.25, seed: int | None = None):
        # no device for now
        super().__init__(seed=seed, std=std)

    def perturbate(self, data: TorchData, num_perturb: int = 1) -> PerturbationResult[TorchData]:  # pylint: disable=arguments-differ
        """Computes perturbation for each sample in the batch.

        Parameters
        ----------
        data : TorchData, i.e. tuple[Tensor, Tensor]
            Input samples on the (X, y) format.
            The first tensor contains the features; the second tensor contains the labels.
            Note that the labels are not used here.
        num_perturb: int
            Number of perturbations to generate.

        Returns
        -------
        PerturbationResult[TorchData]
            ``perturbations`` is a list of perturbed datasets of length ``num_perturb``.
        """
        x, y = data
        perturbations = []

        for _ in range(num_perturb):
            noise = (
                torch.randn(
                    x.shape,
                    dtype=x.dtype,
                    device=x.device,
                    generator=self._get_or_add_device_torch_rn_generator(x.device),
                )
                * self.std
            )
            perturbed_x = x + noise
            perturbations.append((perturbed_x, y))

        return PerturbationResult(perturbations=tuple(perturbations))
