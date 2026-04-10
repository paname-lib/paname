# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Base classes for data perturbation."""

from abc import ABC, abstractmethod
from typing import Generic, TypeVar


BatchT = TypeVar("BatchT")
BatchMaskT = TypeVar("BatchMaskT")


class PerturbationEstimator(ABC, Generic[BatchT, BatchMaskT]):
    """Base class for data perturbation."""

    @abstractmethod
    def perturbate(self, batch: BatchT, **kwargs) -> tuple[BatchT, BatchMaskT]:
        """Computes the perturbation for each sample in the batch.

        Parameters
        ----------
        batch : BatchT
            Input batch sample.
        **kwargs
            Additional arguments that can be used by the perturbator.

        Returns
        -------
        perturbated_batch : BatchT, batch_mask : BatchMaskT
            Perturbated batch and corresponding mask.
        """
        raise NotImplementedError
