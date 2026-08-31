# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

import numpy as np
import pytest
from datasets import Dataset
from paname_core.io import MIADataset
from sklearn.datasets import make_regression


@pytest.fixture(name="data_dict")
def data_dict_fixture():
    regression = make_regression(random_state=42)
    X = regression[0]
    y = regression[1]
    membership = np.ones(shape=X.shape)  # type: ignore
    return {"X": X, "y": y, "membership": membership}


@pytest.fixture(name="data_dict_no_membership")
def data_dict_no_membership_fixture():
    regression = make_regression(random_state=42)
    X = regression[0]
    y = regression[1]
    return {"X": X, "y": y}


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
