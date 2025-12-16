# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

from typing import Sequence

import datasets
import pytest

from paname.attacks.mia.rmia import RMIA
from paname.attacks.mia.shadow_training import StaticReferenceManager
from paname.estimator.base import LossEstimator
from paname.io.dataset import MIADataset


class MockModel(LossEstimator):
    def __init__(self, fixed_loss: float):
        self.fixed_loss = fixed_loss

    def get_loss(self, batch) -> Sequence[float]:
        # Batch is list of items
        return [self.fixed_loss] * len(batch)


def mock_dataloader_builder(dataset: MIADataset):
    return [dataset.dataset["x"]]


@pytest.fixture
def mia_dataset():
    data = {"x": list(range(10)), "membership": [0] * 10}
    ds = datasets.Dataset.from_dict(data)
    return MIADataset(ds)


def test_rmia_score_computation(mia_dataset):
    # Setup
    target_loss = 1.0
    ref_loss = 5.0

    target_model = MockModel(fixed_loss=target_loss)
    ref_model = MockModel(fixed_loss=ref_loss)

    # Use Static Manager
    ref_manager = StaticReferenceManager([ref_model])

    rmia = RMIA(estimator=target_model, reference_manager=ref_manager, n_reference_models=1)

    # Compute Score
    scores = rmia.compute_mia_score(mia_dataset, mock_dataloader_builder)

    # Expected: Ref Loss - Target Loss = 5.0 - 1.0 = 4.0
    assert len(scores) == 10
    assert all(abs(s - 4.0) < 1e-6 for s in scores)


def test_rmia_multiple_references(mia_dataset):
    # Setup
    target_loss = 2.0
    ref_loss_1 = 4.0
    ref_loss_2 = 6.0

    target_model = MockModel(fixed_loss=target_loss)
    ref1 = MockModel(fixed_loss=ref_loss_1)
    ref2 = MockModel(fixed_loss=ref_loss_2)

    ref_manager = StaticReferenceManager([ref1, ref2])

    rmia = RMIA(estimator=target_model, reference_manager=ref_manager, n_reference_models=2)

    scores = rmia.compute_mia_score(mia_dataset, mock_dataloader_builder)

    # Expected: Mean(Ref) - Target = (4+6)/2 - 2 = 5 - 2 = 3.0
    assert all(abs(s - 3.0) < 1e-6 for s in scores)
