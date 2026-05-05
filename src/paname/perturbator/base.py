# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Base classes for data perturbation : BatchT -> BatchT"""

from abc import ABC, abstractmethod
from typing import Generic, TypeVar


BatchT = TypeVar("BatchT")


class PerturbationEstimator(ABC, Generic[BatchT]):
    """Base class for data perturbation."""

    @abstractmethod
    def perturb(self, batch: BatchT) -> BatchT:
        """Computes the perturbation for each sample in the batch.

        Parameters
        ----------
        batch : BatchT
            Input batch sample.

        Returns
        -------
        perturbed_batch : BatchT
            Perturbated batch.
        """
        raise NotImplementedError
