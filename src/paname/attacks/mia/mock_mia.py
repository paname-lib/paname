# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

from collections.abc import Sized

from torch.utils.data import DataLoader

from paname.attacks.mia.abstract_mia import AbstractMIA
from paname.estimator.modelaccess_mixins import ClosedWeightsModelMixin


class MockMIA(AbstractMIA):

    def __init__(self, wrapped_target_model: ClosedWeightsModelMixin):
        super().__init__(wrapped_target_model)

    def fit(self, dataloader: DataLoader, membership_label: list[bool] | None = None) -> None:
        pass

    def predict(self, dataloader: DataLoader) -> list[float]:
        """Lack of __len__ in default Pytorch"""
        assert isinstance(dataloader.dataset, Sized)
        return [0.5] * len(dataloader.dataset)
