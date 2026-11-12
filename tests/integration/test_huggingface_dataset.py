# SPDX-FileCopyrightText: 2026 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

import pytest

from paname.io.huggingface import load_imdb_dataset


@pytest.mark.huggingface
def test_load_imdb_dataset_returns_requested_splits():
    dataset = load_imdb_dataset(seed=42, n_train=10, n_test=5)

    assert set(dataset.keys()) == {"train", "test"}
    assert len(dataset["train"]) == 10
    assert len(dataset["test"]) == 5
    assert set(dataset["train"][0].keys()) == {"text"}
