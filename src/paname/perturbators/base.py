# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Base classes for data perturbation : BatchT -> BatchT"""

import random
from abc import ABC, abstractmethod
from typing import Generic

import numpy as np
import torch

from paname.typing import BatchMask, BatchT


class AbstractPerturbator(ABC, Generic[BatchT]):
    """Base class for data perturbation."""

    def __init__(self, seed: int | None = None) -> None:
        super().__init__()
        self.seed = seed
        self._torch_device_rn_generators: dict[str, torch.Generator] = {}

    @staticmethod
    def _make_base_python_rn_generator(seed: int | None = None) -> random.Random:
        return random.Random(seed)

    @staticmethod
    def _make_numpy_rn_generator(seed: int | None = None) -> np.random.Generator:
        """Get a numpy random generator with object's seed"""
        return np.random.default_rng(seed)

    @staticmethod
    def _make_torch_rn_generator(seed: int | None = None, device: str | torch.device = "cpu") -> torch.Generator:
        """Get a torch random generator with object's seed and a device"""
        g = torch.Generator(device=device)
        if seed is not None:
            g.manual_seed(seed)
        else:
            g.seed()
        return g

    def _get_or_add_device_torch_rn_generator(self, device: torch.device | str) -> torch.Generator:
        """
        Return the torch generator matching the target device, add it if missing
        Mandatory as generators are device specific with torch
        """
        device_str = str(device)

        if device_str not in self._torch_device_rn_generators:
            # create and add a new generator for this specific device
            self._torch_device_rn_generators[device_str] = self._make_torch_rn_generator(
                seed=self.seed, device=device_str
            )

        return self._torch_device_rn_generators[device_str]

    @abstractmethod
    def perturbate(self, batch: BatchT) -> tuple[BatchT | list[BatchT], BatchMask]:
        """Computes the perturbation for each sample in the batch.

        Parameters
        ----------
        batch : BatchT
            Input batch sample.
        **kwargs
            Additional arguments that can be used by the perturbator.

        Returns
        -------
        perturbated_batch : BatchT or list[BatchT], batch_mask : np.ndarray
            Perturbated batch(es) and corresponding mask.
        """
        raise NotImplementedError
