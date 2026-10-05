# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Perturbation for PyTorch & Sklearn classifiers."""

from abc import ABC

import torch

from paname.perturbators.base import AbstractPerturbator, PerturbationResult
from paname.typing import DataT, ScikitData, TorchData


class GaussianNoisePerturbator(AbstractPerturbator[DataT], ABC):
    """Abstract class for Gaussian Noise perturbators"""

    def __init__(self, std: float = 0.25, seed: int | None = None) -> None:
        super().__init__(seed)
        self.std = std


class ScikitGaussianNoisePerturbator(GaussianNoisePerturbator[ScikitData]):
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

    def perturbate(self, data: ScikitData, num_perturb: int = 1) -> PerturbationResult[ScikitData]:
        """Computes perturbation for each sample in the batch.

        Parameters
        ----------
        data : ScikitData, i.e. tuple[np.ndarray, np.ndarray]
            Input samples.
            The first array contains the features; the second array contains the labels.
            Note that the labels are not used here.
        num_perturb: int
            Number of perturbations (variations) to generate.

        Returns
        -------
        PerturbationResult[ScikitData]
            ``variations`` is a list of perturbed variations of length ``num_perturb``,
            where ``masks`` is ``None`` since this perturbator always perturbs every
            sample.
        """
        x, y = data
        variations = []

        for _ in range(num_perturb):
            # Generate a new sample of Gaussian noise, perturb variant shape
            noise = self._np_rn_generator.normal(loc=0.0, scale=self.std, size=x.shape)
            perturbed_x = (x + noise).astype(x.dtype)
            variations.append((perturbed_x, y))

        return PerturbationResult(variations=variations, masks=None)


class TorchGaussianNoisePerturbator(GaussianNoisePerturbator[TorchData]):
    """Additive Gaussian noise pertubator for Torch Datasets.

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

    def perturbate(self, data: TorchData, num_perturb: int = 1) -> PerturbationResult[TorchData]:
        """Computes perturbation for each sample in the batch.

        Parameters
        ----------
        data : TorchData, i.e. tuple[Tensor, Tensor]
            Input samples on the (X, y) format.
            The first tensor contains the features; the second tensor contains the labels.
            Note that the labels are not used here.
        num_perturb: int
            Number of perturbations (variations) to generate.

        Returns
        -------
        PerturbationResult[TorchData]
            ``variations`` is a list of perturbed variations of length ``num_perturb``,
            where ``masks`` is ``None`` since this perturbator always perturbs every
            sample.
        """
        x, y = data
        variations = []

        for _ in range(num_perturb):
            noise = torch.randn_like(x, generator=self._get_or_add_device_torch_rn_generator(x.device)) * self.std
            perturbed_x = x + noise
            variations.append((perturbed_x, y))

        return PerturbationResult(variations=variations, masks=None)
