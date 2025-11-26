# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

from torch.utils.data import DataLoader

from paname.attacks.mia.abstract_mia import AbstractMIA
from paname.estimator.modelaccess_mixins import ClosedWeightsModelMixin
from paname.signals import ModelLoss


class MinKMIA(AbstractMIA):
    """Min-K attack: uses top k% of ngrams."""

    def __init__(self, wrapped_target_model: ClosedWeightsModelMixin, k_percent: float = 0.2):
        super().__init__(wrapped_target_model)
        self.attack_signal = ModelLoss()
        self.k_percent = k_percent

    def fit(self, dataloader: DataLoader, membership_label: list[bool] | None = None) -> None:
        pass

    def predict(self, dataloader: DataLoader) -> list[float]:
        raise NotImplementedError
        """
        TODO this could be just a Signal !!!!!  (But specific to LLM causal model because of the expand=True)
        And cache/factorize the call to logits.
        losses = self.attack_signal(self.wrapped_target_model, dataset, expand=True)
        filtered_losses = [loss[:, : int(self.k_percent * len(sample))].mean() for loss, sample in zip(losses, dataset)]
        return np.array(filtered_losses)
        """
