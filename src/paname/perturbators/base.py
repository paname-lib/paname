# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Base classes for data perturbation : DataT -> PerturbationResult[DataT]."""

import random
from abc import ABC, abstractmethod
from typing import Generic, NamedTuple

import numpy as np
import torch

from paname.typing import DataMask, DataT
from paname.utils.seeding import make_torch_generator


class PerturbationResult(NamedTuple, Generic[DataT]):
    """Container for the output of a perturbation.

    Attributes
    ----------
    perturbations : tuple[DataT, ...]
        The perturbed datasets, one element per generated perturbation.
    masks : tuple[DataMask, ...]
        For each variation, a boolean mask indicating which samples were
        actually perturbed. Empty for perturbators that do not produce
        per-sample masks (datasetwise perturbation).
    """

    perturbations: tuple[DataT, ...]
    masks: tuple[DataMask, ...] = ()


class AbstractPerturbator(ABC, Generic[DataT]):
    """Base class for data perturbation.

    Concrete perturbators must implement :meth:`perturbate`, which turns an
    input dataset into one or more perturbed datasets along with optional
    masks signalling which samples were perturbed.

    Parameters
    ----------
    seed : int | None
        Seed used to initialise the random number generators. ``None`` leaves
        the generators seeded non-deterministically.

    Attributes
    ----------
    seed : int | None
        Seed used to initialise the random number generators.
    _torch_device_rn_generators : dict[str, torch.Generator]
        Per-device torch random number generators, one per distinct device seen
        so far (keys are the string representation of the device).
    """

    def __init__(self, seed: int | None = None) -> None:
        super().__init__()
        self.reset_seed(seed)

    def reset_seed(self, seed: int | None) -> None:
        """Reset every local random generator owned by this perturbator.

        Perturbators deliberately do not seed the process-wide Python, NumPy or
        PyTorch generators.  This keeps independent attacks reproducible without
        changing randomness in the user's application.
        """
        self.seed = seed
        self._python_rn_generator = self._make_base_python_rn_generator(seed)
        self._np_rn_generator = self._make_numpy_rn_generator(seed)
        self._torch_device_rn_generators: dict[str, torch.Generator] = {}

    def _next_seed(self) -> int:
        """Return a deterministic child seed from this perturbator's RNG stream."""
        return int(self._np_rn_generator.integers(0, np.iinfo(np.int64).max))

    @staticmethod
    def _make_base_python_rn_generator(seed: int | None = None) -> random.Random:
        return random.Random(seed)

    @staticmethod
    def _make_numpy_rn_generator(seed: int | None = None) -> np.random.Generator:
        return np.random.default_rng(seed)

    @staticmethod
    def _make_torch_rn_generator(seed: int | None = None, device: str | torch.device = "cpu") -> torch.Generator:
        """Get a torch random generator with object's seed and a device"""
        return make_torch_generator(seed, device)

    def _get_or_add_device_torch_rn_generator(self, device: torch.device | str) -> torch.Generator:
        """Return the torch generator bound to ``device``, creating it if missing.

        Torch generators are device-specific, hence one generator is kept per
        distinct device. The generator is initialised with ``self.seed`` the
        first time a device is seen.

        Parameters
        ----------
        device : torch.device | str
            Target device the generator must be bound to.

        Returns
        -------
        torch.Generator
            The generator associated with ``device``.
        """
        device_str = str(device)

        if device_str not in self._torch_device_rn_generators:
            # create and add a new generator for this specific device
            self._torch_device_rn_generators[device_str] = self._make_torch_rn_generator(
                seed=self.seed, device=device_str
            )

        return self._torch_device_rn_generators[device_str]

    @abstractmethod
    def perturbate(self, data: DataT, num_perturb: int, *args, **kwargs) -> PerturbationResult[DataT]:
        """Generate perturbations of an input dataset.

        Concrete implementations may generate up to ``num_perturb`` perturbations
        for each sample of the dataset; whether ``num_perturb`` is relevant (and
        exposed) is left to the concrete perturbator.

        Parameters
        ----------
        data : DataT
            Input dataset to perturb.
        num_perturb : int
            number of perturbations to compute
        *args
            Positional arguments forwarded to the concrete implementation.
        **kwargs
            Additional arguments that can be used by the concrete perturbator.

        Returns
        -------
        PerturbationResult[DataT]
            The generated perturbations (``PerturbationResult.perturbations``) and,
            for some perturbators, a ``PerturbationResult.masks`` boolean mask
            marking which samples were actually perturbed.
        """
        raise NotImplementedError()
