# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

import datasets
import pytest

from paname.attacks.mia.shadow_training import ShadowTraining, StaticReferenceManager
from paname.io.dataset import MIADataset


class MockModel:
    def __init__(self):
        self.trained_on_hashes = None
        self.is_static = False


class MockTrainer:
    def __call__(self, model: MockModel, dataset: MIADataset) -> MockModel:
        # "Train" the model by storing hashes of the data it saw
        # This allows us to verify which data was used
        data_hashes = [hash(str(x)) for x in dataset.dataset]
        model.trained_on_hashes = set(data_hashes)
        return model


@pytest.fixture
def mia_dataset():
    # Create a simple dataset with integers 0-99
    data = {"id": list(range(100)), "membership": [1] * 100}
    ds = datasets.Dataset.from_dict(data)
    return MIADataset(ds)


def test_shadow_training_run(mia_dataset):
    n_models = 5
    split_ratio = 0.5

    shadow_training = ShadowTraining(model_factory=MockModel, trainer=MockTrainer(), split_ratio=split_ratio)

    results = shadow_training.run(mia_dataset, n_models=n_models)

    assert len(results) == n_models

    dataset_len = len(mia_dataset)
    expected_subset_len = int(dataset_len * split_ratio)

    for result in results:
        # Check indices length
        assert len(result.indices) == expected_subset_len

        # Check that indices are unique (random.sample guarantees this for one sample)
        assert len(set(result.indices)) == len(result.indices)

        # Check validity of indices
        assert all(0 <= idx < dataset_len for idx in result.indices)

        # Check that the model was "trained" on accurate data
        # We reconstruct the expected hashes from indices
        expected_hashes = set([hash(str(mia_dataset.dataset[i])) for i in result.indices])
        assert result.model.trained_on_hashes == expected_hashes


def test_shadow_training_randomness(mia_dataset):
    # Verify that different models get different splits
    n_models = 2
    shadow_training = ShadowTraining(model_factory=MockModel, trainer=MockTrainer(), split_ratio=0.5)

    results = shadow_training.run(mia_dataset, n_models=n_models)

    indices1 = set(results[0].indices)
    indices2 = set(results[1].indices)

    # It is extremely unlikely that two random 50% splits of 100 items are identical
    assert indices1 != indices2


def test_static_reference_manager(mia_dataset):
    models = [MockModel() for _ in range(3)]
    for m in models:
        m.is_static = True

    manager = StaticReferenceManager(models)
    results = manager.run(mia_dataset, n_models=2)

    assert len(results) == 2
    for res in results:
        assert res.indices is None
        assert res.model.is_static
        assert res.model in models

    # Request more than available
    results_overflow = manager.run(mia_dataset, n_models=10)
    assert len(results_overflow) == 3
