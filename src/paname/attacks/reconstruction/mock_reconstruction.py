# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

from collections.abc import Sized

import torch
from torch.utils.data import DataLoader

from paname.estimator.base_estimator import WrappedTargetModel


class MockReconstructionAttack:

    def __init__(self):
        pass

    def predict(self, wrapped_target_model: WrappedTargetModel, dataloader: DataLoader):
        """Mock Reconstruction attack yields half of training samples"""

        assert isinstance(dataloader.dataset, Sized)

        evens = list(range(0, len(dataloader.dataset), 2))
        dataset_evens = torch.utils.data.Subset(dataloader.dataset, evens)
        return dataset_evens
