# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

from abc import ABC

from torch.utils.data import DataLoader

from paname.estimator.modelaccess_mixins import ClosedWeightsModelMixin
from paname.metrics import MIAMetrics


class AbstractMIA(ABC):

    def __init__(self, wrapped_target_model: ClosedWeightsModelMixin):
        self.wrapped_target_model = wrapped_target_model
        self._is_fitted = False
        self._check_params()

    def fit(self, dataloader: DataLoader, membership_label: list[bool] | None = None) -> None:
        raise NotImplementedError

    def predict(self, dataloader: DataLoader) -> list[float]:
        raise NotImplementedError

    def score(self, dataloader: DataLoader, membership_label: list[bool]) -> MIAMetrics:
        membership_score = self.predict(dataloader)

        # Compute metrics
        metrics = MIAMetrics(membership_label, membership_score)
        return metrics

    def _check_params(self):

        # TODO checks if we know the model wrapper and if the model wrapper is compatible with the attack
        if self.wrapped_target_model is None:
            raise ValueError("Target model not found")

    @property
    def is_fitted(self) -> bool:
        """Whether the attack has been fitted."""
        return self._is_fitted
