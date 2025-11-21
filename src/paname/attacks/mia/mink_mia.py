import numpy as np

from paname.attacks.abstract_mia import AbstractMIA
from paname.estimator.base_estimator import WrappedTargetModel
from paname.signals import ModelLoss


class MinKMIA(AbstractMIA):
    """Min-K attack: uses top k% of ngrams."""

    def __init__(self, wrapped_target_model: WrappedTargetModel, k_percent: float = 0.2):
        self.wrapped_target_model = wrapped_target_model
        self.attack_signal = ModelLoss()
        self.k_percent = k_percent

    def fit(self, dataset):
        raise NotImplementedError

    def predict(self, dataset):
        # TODO this could be just a Signal !!!!!  (But specific to LLM causal model because of the expand=True) And cache/factorize the call to logits.
        losses = self.attack_signal(self.wrapped_target_model, dataset, expand=True)
        filtered_losses = [loss[:, : int(self.k_percent * len(sample))].mean() for loss, sample in zip(losses, dataset)]
        return np.array(filtered_losses)
