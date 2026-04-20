# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

from datasets import Dataset

from paname.io import mimir_dataset


def _fake_load_dataset(*_args, split, **_kwargs):
    if split.endswith("_nonmember"):
        return Dataset.from_dict({"text": ["non-member-a", "non-member-b"]})
    return Dataset.from_dict({"text": ["member-a", "member-b", "member-c"]})


def test_load_mimir_split_labels(monkeypatch):
    monkeypatch.setattr(mimir_dataset, "load_dataset", _fake_load_dataset)

    ds = mimir_dataset.load_mimir_split(subset="pile_cc")

    labels = ds.huggingface_dataset["membership"]
    assert labels == [1, 1, 1, 0, 0]
    assert ds.huggingface_dataset["text"] == [
        "member-a",
        "member-b",
        "member-c",
        "non-member-a",
        "non-member-b",
    ]


def test_load_mimir_split_truncation(monkeypatch):
    monkeypatch.setattr(mimir_dataset, "load_dataset", _fake_load_dataset)

    ds = mimir_dataset.load_mimir_split(subset="pile_cc", n_samples=1)

    labels = ds.huggingface_dataset["membership"]
    assert labels.count(1) == 1
    assert labels.count(0) == 1
