# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

from torch.utils.data import DataLoader

from paname.attacks.mia.abstract_mia import AbstractMIA
from paname.estimator.modelaccess_mixins import ClosedWeightsModelMixin
from paname.signals import ModelLoss


class LossMIA(AbstractMIA):

    def __init__(self, wrapped_target_model: ClosedWeightsModelMixin):
        super().__init__(wrapped_target_model)
        self.attack_signal = ModelLoss()

    def fit(self, dataloader: DataLoader, membership_label: list[bool] | None = None) -> None:
        pass

    def predict(self, dataloader: DataLoader) -> list[float]:
        return self.attack_signal(self.wrapped_target_model, dataloader)
