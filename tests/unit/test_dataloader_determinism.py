# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

# pylint: disable=redefined-outer-name

import pytest
import torch
from paname_core.io.dataset import raise_if_non_deterministic_dataloader
from torch.utils.data import DataLoader, TensorDataset


@pytest.fixture
def simple_tensor_dataset():
    x = torch.randn(16, 3)
    y = torch.randint(0, 2, (16,))
    return TensorDataset(x, y)


class TestCheckDataloaderDeterminism:
    def test_deterministic_dataloader_passes(self, simple_tensor_dataset):
        dl = DataLoader(simple_tensor_dataset, batch_size=4, shuffle=False, drop_last=False)
        raise_if_non_deterministic_dataloader(dl)

    def test_shuffled_dataloader_raises(self, simple_tensor_dataset):
        dl = DataLoader(simple_tensor_dataset, batch_size=4, shuffle=True)
        with pytest.raises(ValueError, match="shuffle"):
            raise_if_non_deterministic_dataloader(dl)

    def test_drop_last_raises(self, simple_tensor_dataset):
        dl = DataLoader(simple_tensor_dataset, batch_size=4, shuffle=False, drop_last=True)
        with pytest.raises(ValueError, match="drop_last"):
            raise_if_non_deterministic_dataloader(dl)

    def test_non_pytorch_dataloader_raises(self):
        """A plain list iterator should log a warning but not raise."""
        plain_iterable = [[1, 2], [3, 4]]
        with pytest.raises(ValueError, match="non-PyTorch dataloader"):
            raise_if_non_deterministic_dataloader(plain_iterable)
