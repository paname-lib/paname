# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

import numpy as np
import pytest
from datasets import Dataset
from sklearn.datasets import make_regression

from paname.io import MIADataset


@pytest.fixture
def data_dict():
    regression = make_regression(random_state=42)
    X = regression[0]
    y = regression[1]
    membership = np.ones(shape=X.shape)  # type: ignore
    return {"X": X, "y": y, "membership": membership}


@pytest.fixture
def data_dict_no_membership():
    regression = make_regression(random_state=42)
    X = regression[0]
    y = regression[1]
    return {"X": X, "y": y}


def test_from_dict(data_dict):
    dataset = Dataset.from_dict(data_dict)
    dataset = MIADataset(dataset)
    assert len(dataset) == 100


def test_from_dict_no_membership(data_dict_no_membership):
    with pytest.raises(KeyError):
        MIADataset(Dataset.from_dict(data_dict_no_membership))
