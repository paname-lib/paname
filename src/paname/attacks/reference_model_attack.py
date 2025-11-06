# TODO These should be externalized
import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier

from paname.attacks.abstract_mia import AbstractMIA
from paname.estimator.base_estimator import WrappedTargetModel
from paname.signals import ModelLoss


class ReferenceModelMIA(AbstractMIA):

    def __init__(self, wrapped_target_model: WrappedTargetModel, wrapped_reference_model: WrappedTargetModel):
        self.wrapped_target_model = wrapped_target_model
        self.wrapped_reference_model = wrapped_reference_model
        self.attack_signal = (
            ModelLoss()
        )  # TODO should we get a loss with stride ? https://huggingface.co/docs/transformers/perplexity

    def fit(self, dataset):
        raise NotImplementedError

    def predict(self, dataset):
        target_losses = self.attack_signal(self.wrapped_target_model, dataset, expand=True)
        reference_losses = self.attack_signal(self.wrapped_reference_model, dataset, expand=True)
        return np.array(
            [(loss - reference_loss).mean() for loss, reference_loss in zip(target_losses, reference_losses)]
        )
