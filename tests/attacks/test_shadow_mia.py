# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

from typing import Any, Sequence

import datasets
import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from paname.attacks.mia.shadow_mia import ShadowMIA
from paname.attacks.mia.shadow_training import ShadowTraining
from paname.estimator.base import LossEstimator
from paname.io.dataset import MIADataset


# --- Mocks ---


class MockModel(LossEstimator):
    def __init__(self):
        self.trained_on_hashes = set()

    def get_loss(self, batch) -> Sequence[float]:
        # Batch is list of items. Item is dict with "x"
        # Determine if item was in training set
        losses = []
        for x in batch:
            # We assume simple string/int items
            item_hash = hash(str(x))
            if item_hash in self.trained_on_hashes:
                losses.append(0.0)  # Low loss for members
            else:
                losses.append(1.0)  # High loss for non-members
        return losses


class MockTrainer:
    def __call__(self, model: MockModel, dataset: MIADataset) -> MockModel:
        # "Train"
        data_hashes = [hash(str(x["x"])) for x in dataset.dataset]
        model.trained_on_hashes = set(data_hashes)
        return model


def mock_dataloader_builder(dataset: MIADataset):
    # Simple iterator yielding the whole dataset x column as one batch (or list of items)
    # The MockModel expects list of items to behave somewhat like a batch
    return [dataset.dataset["x"]]


# --- Tests ---


@pytest.fixture
def mia_dataset():
    # 100 samples
    data = {"x": list(range(100)), "membership": [1] * 100}
    ds = datasets.Dataset.from_dict(data)
    return MIADataset(ds)


def test_shadow_mia_fit_and_score(mia_dataset):
    # 1. Setup
    model_factory = MockModel
    trainer = MockTrainer()

    shadow_training = ShadowTraining(model_factory=model_factory, trainer=trainer, split_ratio=0.5)

    attack_model = LogisticRegression()

    def attack_trainer(model, dataset: MIADataset):
        # Extract features and labels from MIADataset
        # dataset has "signal" and "membership"
        signals = [x["signal"] for x in dataset.dataset]
        labels = [x["membership"] for x in dataset.dataset]

        X = np.array(signals).reshape(-1, 1)
        y = np.array(labels)
        model.fit(X, y)
        return model

    def attack_scorer(model, dataset: MIADataset):
        signals = [x["signal"] for x in dataset.dataset]
        X = np.array(signals).reshape(-1, 1)

        # Binary classification proba for class 1
        probs = model.predict_proba(X)
        return probs[:, 1].tolist()

    # Target model (simulate it being trained on first 50 samples)
    target_model = MockModel()
    # We manually set its training data
    target_model.trained_on_hashes = set([hash(str(i)) for i in range(50)])

    shadow_mia = ShadowMIA(
        estimator=target_model,
        shadow_training=shadow_training,
        attack_model=attack_model,
        attack_trainer=attack_trainer,
        attack_scorer=attack_scorer,
        n_shadow_models=5,
    )

    # 2. Fit
    # This will train 5 shadow models, generate signals (0s and 1s), and train LogReg
    shadow_mia.fit_mia(mia_dataset, mock_dataloader_builder)

    # Check if attack model is fitted
    assert hasattr(attack_model, "coef_")

    # 3. Score
    # We score the whole dataset
    # Items 0-49 are IN (target model has them), so loss should be 0.0 -> Score ~ 1.0 (member)
    # Items 50-99 are OUT, loss 1.0 -> Score ~ 0.0 (non-member)

    scores = shadow_mia.compute_mia_score(mia_dataset, mock_dataloader_builder)

    assert len(scores) == 100

    # Verify scores are discriminative
    in_scores = scores[:50]
    out_scores = scores[50:]

    assert np.mean(in_scores) > 0.9  # Should be very confident
    assert np.mean(out_scores) < 0.1  # Should be very confident
