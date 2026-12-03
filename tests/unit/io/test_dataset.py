# SPDX-FileCopyrightText: 2026 PANAME Consortium (ANSSI, CNIL, Inria and PEReN)
#
# SPDX-License-Identifier: MIT

import logging
from typing import cast

import numpy as np
import pytest
from datasets import Dataset
from sklearn.datasets import make_regression
from torch.utils.data import Dataset as TorchDataset

from paname.io import InvalidMembershipError, PanameDataset
from paname.io.dataset import split_calibration_and_audit


@pytest.fixture(name="data_dict")
def data_dict_fixture():
    regression = make_regression(random_state=42)
    X = regression[0]
    y = regression[1]
    membership = np.ones(shape=len(X), dtype=bool)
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
    dataset = PanameDataset(dataset)
    assert pytest.approx(np.sum(dataset[2]["X"])) == 8.66373066
    assert pytest.approx(np.sum(dataset[2]["y"])) == -135.1086


def test_len(data_dict):
    dataset = Dataset.from_dict(data_dict)
    dataset = PanameDataset(dataset)
    assert len(dataset) == 100


def test_len_raises_clear_error_when_backend_has_no_length(caplog):
    class UnSizedDataset:
        """Deliberately missing ``__len__`` (like an unsized IterableDataset)."""

        def __getitem__(self, index: int):
            return index

    # Construction stays tolerant: the missing length only logs a warning.
    with caplog.at_level(logging.WARNING):
        dataset = PanameDataset(UnSizedDataset())  # type: ignore
    assert "does not implement '__len__'" in caplog.text

    # The size is only needed later; then a clear error is raised.
    with pytest.raises(TypeError, match="does not implement '__len__'"):
        _ = len(dataset)


def test_init_missing_required_column(data_dict_no_membership, caplog):
    data = Dataset.from_dict(data_dict_no_membership)

    # Construction is tolerant: a missing membership feature only warns.
    with caplog.at_level(logging.WARNING):
        dataset = PanameDataset(data)
    assert "no 'membership' feature" in caplog.text

    # Accessing the labels raises a clear InvalidMembershipError.
    with pytest.raises(InvalidMembershipError):
        _ = dataset.membership


def test_init_imbalanced_dataset(data_dict_imbalanced_members, caplog):
    caplog.clear()

    with caplog.at_level(logging.WARNING):
        PanameDataset(Dataset.from_dict(data_dict_imbalanced_members))

    assert "Dataset is imbalanced" in caplog.text


def test_split_calibration_and_audit_splits_members_and_nonmembers_evenly():
    data = {
        "text": ["m1", "m2", "m3", "m4", "n1", "n2", "n3", "n4"],
        "membership": [1, 1, 1, 1, 0, 0, 0, 0],
    }
    dataset = PanameDataset(Dataset.from_dict(data))

    calibration, audit = split_calibration_and_audit(dataset)

    assert len(calibration) == 4
    assert len(audit) == 4
    assert int(np.sum(calibration.membership)) == 2
    assert int(np.sum(audit.membership)) == 2
    calibration_texts = list(cast(Dataset, calibration.ds)["text"])
    audit_texts = list(cast(Dataset, audit.ds)["text"])
    assert sorted(calibration_texts + audit_texts) == sorted(data["text"])
    assert not set(calibration_texts) & set(audit_texts)


def test_split_calibration_and_audit_handles_odd_counts():
    data = {
        "text": ["m1", "m2", "m3", "n1", "n2"],
        "membership": [1, 1, 1, 0, 0],
    }
    dataset = PanameDataset(Dataset.from_dict(data))

    calibration, audit = split_calibration_and_audit(dataset)

    assert len(calibration) == 2
    assert len(audit) == 3
    assert int(np.sum(calibration.membership)) == 1
    assert int(np.sum(audit.membership)) == 2


class _TorchMembershipDataset(TorchDataset):
    def __init__(self, n_samples: int, membership):
        self.n_samples = n_samples
        self.membership = membership

    def __len__(self) -> int:
        return self.n_samples

    def __getitem__(self, index: int):
        return index


def test_init_logs_huggingface_dataset_format(caplog):
    hf_dataset = Dataset.from_dict({"text": ["sample"], "membership": [True]})

    with caplog.at_level(logging.INFO, logger="paname.io.dataset"):
        PanameDataset(hf_dataset)

    # Log the dataset type and per-column types, not the first observation.
    assert "Dataset format: type=Dataset" in caplog.text
    assert "n_samples=1" in caplog.text
    assert "feature_types=" in caplog.text
    assert "'membership'" in caplog.text
    assert "'text'" in caplog.text
    assert "'text': 'sample'" not in caplog.text


def test_dataset_info_is_overridable_per_backend():
    hf_dataset = PanameDataset(Dataset.from_dict({"text": ["sample"], "membership": [True]}))
    torch_dataset = PanameDataset(_TorchMembershipDataset(1, [True]))

    hf_info = hf_dataset.dataset_info
    assert hf_info["type"] == "Dataset"
    assert hf_info["n_samples"] == 1
    assert "feature_types" in hf_info
    assert "'membership'" in str(hf_info["feature_types"])
    assert "'text'" in str(hf_info["feature_types"])

    # The default (non-columnar backend) only reports the base fields.
    torch_info = torch_dataset.dataset_info
    assert torch_info["type"] == "_TorchMembershipDataset"
    assert torch_info["n_samples"] == 1
    assert "feature_types" not in torch_info

    # A backend-specific subclass can enrich the default descriptor.
    class EnrichedDataset(PanameDataset):
        @property
        def dataset_info(self) -> dict[str, object]:
            return {**super().dataset_info, "extra": "value"}

    enriched = EnrichedDataset(_TorchMembershipDataset(1, [True]))
    assert enriched.dataset_info["extra"] == "value"


def test_init_logs_torch_dataset_format_without_feature_types(caplog):
    with caplog.at_level(logging.INFO, logger="paname.io.dataset"):
        PanameDataset(_TorchMembershipDataset(1, [True]))

    assert "Dataset format: type=_TorchMembershipDataset" in caplog.text
    assert "n_samples=1" in caplog.text
    assert "feature_types=" not in caplog.text


def test_init_warns_instead_of_raising_on_bad_format(caplog):
    with caplog.at_level(logging.WARNING, logger="paname.io.dataset"):
        dataset = PanameDataset(_TorchMembershipDataset(2, ["1", "0"]))

    # Construction does not fail on an unexpected format, it logs a warning.
    assert "Could not validate the 'membership' feature" in caplog.text

    # The strict validation is still raised when the labels are accessed.
    with pytest.raises(InvalidMembershipError, match="Membership labels must be booleans or 0/1 numbers"):
        _ = dataset.membership


@pytest.mark.parametrize("labels", [[True, False, True], [1, 0, 1], [1.0, 0.0, 1.0]])
def test_membership_accepts_bool_int_and_float_and_normalizes_to_bool(labels):
    hf_dataset = PanameDataset(Dataset.from_dict({"x": [10, 20, 30], "membership": labels}))
    torch_dataset = PanameDataset(_TorchMembershipDataset(3, labels))

    for dataset in (hf_dataset, torch_dataset):
        membership = dataset.membership
        assert membership.dtype == np.bool_
        assert membership.shape == (3,)
        assert list(membership) == [True, False, True]


def test_membership_accepts_empty_dataset():
    dataset = PanameDataset(Dataset.from_dict({"x": [], "membership": []}))

    assert len(dataset) == 0
    assert dataset.membership.dtype == np.bool_
    assert dataset.membership.shape == (0,)


@pytest.mark.parametrize(
    "invalid_membership",
    [
        ["1", "0"],
        ["true", "false"],
        [b"1", b"0"],
        [1, None],
        None,
        [1 + 0j, 0j],
    ],
)
def test_membership_rejects_non_boolean_or_non_numeric_types(invalid_membership):
    dataset = PanameDataset(_TorchMembershipDataset(2, invalid_membership))
    with pytest.raises(InvalidMembershipError, match="Membership labels must be booleans or 0/1 numbers"):
        _ = dataset.membership


def test_membership_rejects_string_column_in_huggingface_dataset():
    hf_dataset = Dataset.from_dict({"x": [1, 2], "membership": ["1", "0"]})

    dataset = PanameDataset(hf_dataset)
    with pytest.raises(InvalidMembershipError, match="Membership labels must be booleans or 0/1 numbers"):
        _ = dataset.membership


@pytest.mark.parametrize(
    "invalid_membership",
    [
        [0, 2],
        [-1, 1],
        [0.5, 1.0],
        [0.0, np.nan],
        [1.0, np.inf],
        [0.0, -np.inf],
    ],
)
def test_membership_rejects_non_binary_or_non_finite_values(invalid_membership):
    dataset = PanameDataset(_TorchMembershipDataset(2, invalid_membership))
    with pytest.raises(InvalidMembershipError, match="only binary values"):
        _ = dataset.membership


@pytest.mark.parametrize(
    "invalid_membership",
    [
        True,
        1,
        np.ones((2, 1), dtype=bool),
        np.ones((2, 3), dtype=float),
        [[1], [0, 1]],
    ],
)
def test_membership_rejects_malformed_shapes(invalid_membership):
    dataset = PanameDataset(_TorchMembershipDataset(2, invalid_membership))
    with pytest.raises(InvalidMembershipError, match="1D array"):
        _ = dataset.membership


def test_membership_rejects_length_mismatch():
    dataset = PanameDataset(_TorchMembershipDataset(3, [True, False]))
    with pytest.raises(InvalidMembershipError, match="does not match dataset length"):
        _ = dataset.membership


def test_membership_revalidates_mutable_dataset():
    raw_dataset = _TorchMembershipDataset(2, [True, False])
    dataset = PanameDataset(raw_dataset)

    raw_dataset.membership = [1, 2]
    with pytest.raises(InvalidMembershipError, match="only binary values"):
        _ = dataset.membership


def test_membership_validation_does_not_load_lazy_pytorch_samples():
    class LazyTorchDataset(TorchDataset):
        membership = [1, 0, 1]

        def __len__(self) -> int:
            return 3

        def __getitem__(self, index: int):
            raise AssertionError("Sample access must not be triggered by membership validation.")

    dataset = PanameDataset(LazyTorchDataset())

    assert list(dataset.membership) == [True, False, True]
