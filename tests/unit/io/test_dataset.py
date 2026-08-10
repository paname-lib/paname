# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

import inspect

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


def test_create_dataset(data_dict):
    dataset = MIADataset.create_dataset(
        x=data_dict["X"],
        y=data_dict["y"],
        membership=np.ones(len(data_dict["X"]), dtype=bool),
    )

    assert isinstance(dataset, MIADataset)
    assert dataset.huggingface_dataset.column_names == ["x", "y", "membership"]
    assert len(dataset) == 100
    assert pytest.approx(np.sum(dataset[2]["x"])) == 8.66373066
    assert pytest.approx(np.sum(dataset[2]["y"])) == -135.1086
    assert dataset[2]["membership"] is True


def test_create_dataset_with_scalar_membership(data_dict):
    dataset = MIADataset.create_dataset(
        x=data_dict["X"],
        y=data_dict["y"],
        membership=True,
    )

    assert len(dataset) == 100
    assert dataset.huggingface_dataset["membership"] == [True] * 100


def test_create_dataset_requires_membership_as_keyword():
    membership_parameter = inspect.signature(MIADataset.create_dataset).parameters["membership"]
    assert membership_parameter.kind is inspect.Parameter.KEYWORD_ONLY


def test_create_dataset_from_generator(tmp_path):
    def generate_samples():
        yield {"x": [1, 2], "y": 0, "membership": True}
        yield {"x": [3, 4], "y": 1, "membership": False}

    dataset = MIADataset.create_dataset_from_generator(generate_samples, cache_dir=str(tmp_path))

    assert isinstance(dataset, MIADataset)
    assert dataset.huggingface_dataset.column_names == ["x", "y", "membership"]
    assert len(dataset) == 2
    assert dataset[0] == {"x": [1, 2], "y": 0, "membership": True}
    assert dataset[1] == {"x": [3, 4], "y": 1, "membership": False}


def test_init_missing_required_column(data_dict_no_membership):
    with pytest.raises(KeyError):
        MIADataset(Dataset.from_dict(data_dict_no_membership))
