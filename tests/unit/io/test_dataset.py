# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

import logging

import numpy as np
import pytest
from datasets import Dataset
from sklearn.datasets import make_regression

from paname.io import MIADataset


@pytest.fixture(name="data_dict")
def data_dict_fixture():
    regression = make_regression(random_state=42)
    X = regression[0]
    y = regression[1]
    membership = np.ones(shape=X[0].shape)  # type: ignore
    return {"X": X, "y": y, "membership": membership}


@pytest.fixture(name="data_dict_no_membership")
def data_dict_no_membership_fixture():
    regression = make_regression(random_state=42)
    X = regression[0]
    y = regression[1]
    return {"X": X, "y": y}


@pytest.fixture(name="data_dict_imbalanced_members", params=[0.2, 0.4, 0.6, 0.8])
def data_dict_imbalanced_members(request):

    regression = make_regression(random_state=42)
    X = regression[0]
    y = regression[1]

    part_members = int(len(X) * request.param)
    membership = np.concatenate([np.zeros(part_members), np.ones(len(X) - part_members)])

    return {"X": X, "y": y, "membership": membership}


def test_get_item(data_dict):
    dataset = Dataset.from_dict(data_dict)
    dataset = MIADataset(dataset)
    assert pytest.approx(np.sum(dataset[2]["X"])) == 8.66373066
    assert pytest.approx(np.sum(dataset[2]["y"])) == -135.1086


def test_len(data_dict):
    dataset = Dataset.from_dict(data_dict)
    dataset = MIADataset(dataset)
    assert len(dataset) == 100


def test_init_missing_required_column(data_dict_no_membership):
    with pytest.raises(KeyError):
        MIADataset(Dataset.from_dict(data_dict_no_membership))


def test_init_imbalanced_dataset(data_dict_imbalanced_members, caplog):
    caplog.clear()

    with caplog.at_level(logging.WARNING):
        MIADataset(Dataset.from_dict(data_dict_imbalanced_members))

    assert "MIA dataset is imbalanced" in caplog.text
