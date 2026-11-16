# SPDX-FileCopyrightText: 2026 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Audit diagnostics with tiny datasets and fake attacks."""

import logging
from unittest.mock import Mock

import numpy as np
import pytest
from datasets import Dataset

from paname.extraction_techniques.mia.base import AbstractMIA
from paname.io.dataset import PanameDataset
from paname.mia_runner import run_mia_audit
from paname.use_case import PanameUseCase


@pytest.fixture(name="audit_inputs")
def fake_audit_inputs():
    dataset = PanameDataset(Dataset.from_dict({"membership": [True, True, False, False]}))
    use_case = PanameUseCase(
        name="dummy-use-case",
        target_model_name="dummy-model",
        model_wrapper_factory=Mock(),
        audit_dataset_factory=Mock(return_value=dataset),
        calibration_dataset_factory=Mock(return_value=dataset),
        dataloader_builder=Mock(),
    )
    attack = Mock(spec=AbstractMIA)
    attack.requires_fitting = True
    attack.compute_mia_score.return_value = np.array([0.8, 0.9, 0.1, 0.2])
    return use_case, attack


def test_audit_logs_stages_and_completion(audit_inputs, tmp_path, caplog):
    use_case, attack = audit_inputs
    with caplog.at_level(logging.INFO, logger="paname"):
        results = run_mia_audit(use_case, [attack], tmp_path)
    assert list(results) == [attack.__class__.__name__]
    attack.fit_mia.assert_called_once()
    assert "dummy-use-case" in caplog.text
    assert "dummy-model" in caplog.text
    assert "Loading audit and calibration datasets" in caplog.text
    assert "Fitting attack" in caplog.text
    assert "Scoring attack" in caplog.text
    assert "Completed attack" in caplog.text
    assert "Completed audit" in caplog.text
    runner_records = [record for record in caplog.records if record.name == "paname.mia_runner"]
    assert all(record.levelno == logging.INFO for record in runner_records)
    assert all(record.levelno < logging.ERROR for record in caplog.records)


def test_failed_attack_propagates_with_stage_diagnostic(audit_inputs, tmp_path, caplog):
    use_case, attack = audit_inputs
    failure = RuntimeError("Backend unavailable")
    attack.compute_mia_score.side_effect = failure
    with caplog.at_level(logging.INFO, logger="paname"), pytest.raises(RuntimeError) as raised:
        run_mia_audit(use_case, [attack], tmp_path)
    assert raised.value is failure
    assert "Scoring attack" in caplog.text
    assert "Completed audit" not in caplog.text
    assert all(record.levelno < logging.ERROR for record in caplog.records)
