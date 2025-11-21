from torch.utils.data import DataLoader

from paname.attacks.mia.abstract_mia import AbstractMIA
from paname.estimator.base_estimator import WrappedTargetModel
from paname.signals import ModelLoss


class LossMIA(AbstractMIA):

    def __init__(self, wrapped_target_model: WrappedTargetModel):
        self.wrapped_target_model = wrapped_target_model
        self.attack_signal = ModelLoss()

    def fit(self, dataloader: DataLoader):
        pass

    def predict(self, dataloader: DataLoader) -> list[float]:
        return self.attack_signal(self.wrapped_target_model, dataloader)
