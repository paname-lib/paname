from paname.estimator.base_estimator import WrappedTargetModel
from paname.io.dataset import Dataset
from paname.metrics import MIAMetrics


class AbstractMIA:

    def __init__(self, wrapped_target_model: WrappedTargetModel):
        self.wrapped_target_model = wrapped_target_model
        self._is_fitted = False
        self._check_params()

    def fit(self, dataset: Dataset, membership_label: list[bool] | None = None) -> None:
        raise NotImplementedError

    def predict(self, dataset: Dataset) -> list[float]:
        raise NotImplementedError

    def score(self, dataset: Dataset, membership_label: list[bool]) -> MIAMetrics:
        membership_score = self.predict(dataset)

        # Compute metrics
        metrics = MIAMetrics(memberhsip_label, membership_score)
        return metrics

    def _check_params(self):

        # TODO checks if we know the model wrapper and if the model wrapper is compatible with the attack
        if self.wrapped_target_model is None:
            raise ValueError("Target model not found")

    @property
    def is_fitted(self) -> bool:
        """Whether the attack has been fitted."""
        return self._is_fitted
