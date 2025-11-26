# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

from torch.utils.data import DataLoader

from paname.attacks.mia.abstract_mia import AbstractMIA
from paname.estimator.modelaccess_mixins import ClosedWeightsModelMixin
from paname.signals import ModelLoss


class ReferenceModelMIA(AbstractMIA):

    def __init__(self, wrapped_target_model: ClosedWeightsModelMixin, wrapped_reference_model: ClosedWeightsModelMixin):
        super().__init__(wrapped_target_model)
        self.wrapped_reference_model = wrapped_reference_model
        self.attack_signal = ModelLoss()

    def fit(self, dataloader: DataLoader, membership_label: list[bool] | None = None) -> None:
        raise NotImplementedError

    def predict(self, dataloader: DataLoader) -> list[float]:
        target_losses = self.attack_signal(self.wrapped_target_model, dataloader)
        reference_losses = self.attack_signal(self.wrapped_reference_model, dataloader)
        return [(loss - reference_loss) for loss, reference_loss in zip(target_losses, reference_losses)]
