# TODO These should be externalized
import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier

from paname.attacks.abstract_mia import AbstractMIA
from paname.estimator.base_estimator import WrappedTargetModel
from paname.signals import ModelLoss


class LossMIA(AbstractMIA):

    def __init__(self, wrapped_target_model: WrappedTargetModel):
        self.wrapped_target_model = wrapped_target_model
        self.attack_signal = ModelLoss()

    def fit(self, dataset):
        raise NotImplementedError

    def predict(self, dataset):
        return self.attack_signal(self.wrapped_target_model, dataset)
