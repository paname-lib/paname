# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Tests for the Hugging Face text helpers shared by the use cases."""

import pytest

from paname_use_cases.utils.huggingface_text_helpers import load_imdb_dataset


pytestmark = pytest.mark.huggingface


def test_load_imdb_dataset_returns_requested_splits():
    dataset = load_imdb_dataset(seed=42, n_train=10, n_test=5)

    assert set(dataset.keys()) == {"train", "test"}
    assert len(dataset["train"]) == 10
    assert len(dataset["test"]) == 5
    assert set(dataset["train"][0].keys()) == {"text"}


def test_load_imdb_dataset_seed_controls_shuffle():
    first = load_imdb_dataset(seed=42, n_train=10, n_test=5)
    same_seed = load_imdb_dataset(seed=42, n_train=10, n_test=5)
    other_seed = load_imdb_dataset(seed=43, n_train=10, n_test=5)

    assert first["train"][0]["text"] == same_seed["train"][0]["text"]
    assert first["train"][0]["text"] != other_seed["train"][0]["text"]
