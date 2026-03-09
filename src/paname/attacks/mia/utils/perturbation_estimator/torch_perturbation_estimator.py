# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

"""Signal extraction for PyTorch classifiers."""

import numpy as np
import torch

from paname.torch_pertubation_estimator.base import PerturbationEstimator


TorchBatch = tuple[torch.Tensor, torch.Tensor]
TorchBatchLabels = np.array


class TorchGaussianNoisePerturbator(PerturbationEstimator[TorchBatch]):
    """Additive Gaussian noise pertubator for Torch Datasets.

    Parameters
    ----------
    model : torch.nn.Module
        Target classifier.
    criterion : torch.nn.Module
        Loss function.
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
        noise = torch.randn_like(inputs, device=x.device) * std
        x = x + noise
        return (x, y)
