# TODO These should be externalized
import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from torch.utils.data import DataLoader

from paname.attacks.mia.abstract_mia import AbstractMIA
from paname.estimator.base_estimator import WrappedTargetModel
from paname.signals import ModelLoss


class ReferenceModelMIA(AbstractMIA):

    def __init__(self, wrapped_target_model: WrappedTargetModel, wrapped_reference_model: WrappedTargetModel):
        super().__init__(wrapped_target_model)
        self.wrapped_reference_model = wrapped_reference_model
        self.attack_signal = ModelLoss()

    def fit(self, dataloader: DataLoader, membership_label: list[bool] | None = None) -> None:
        raise NotImplementedError

    def predict(self, dataloader: DataLoader) -> list[float]:
        target_losses = self.attack_signal(self.wrapped_target_model, dataloader)
        reference_losses = self.attack_signal(self.wrapped_reference_model, dataloader)
        return [(loss - reference_loss) for loss, reference_loss in zip(target_losses, reference_losses)]
