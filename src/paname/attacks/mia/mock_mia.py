from torch.utils.data import DataLoader

from paname.attacks.mia.abstract_mia import AbstractMIA
from paname.estimator.base_estimator import WrappedTargetModel


class MockMIA(AbstractMIA):

    def __init__(self, wrapped_target_model: WrappedTargetModel):
        super().__init__(wrapped_target_model)

    def fit(self, dataloader: DataLoader, membership_label: list[bool] | None = None) -> None:
        pass

    def predict(self, dataloader: DataLoader) -> list[float]:
        return [0.5] * len(dataloader.dataset)
