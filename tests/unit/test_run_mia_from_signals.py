# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Tests for :func:`run_mia_audit_from_signals` and the deprecated ``signal_extractor`` alias."""

import numpy as np
import pytest
from sklearn.exceptions import NotFittedError

from paname.extraction_techniques.mia.lira import LiRA
from paname.extraction_techniques.mia.loss import LossMIA
from paname.extraction_techniques.mia.rmia import RMIA
from paname.extraction_techniques.mia.shokri2017 import DirectAttackModelMIA
from paname.mia_runner import run_mia_audit_from_signals
from paname.signal_extraction.extractors import LossExtractor


class FakeWrapper:
    def __init__(self, loss_value=np.array([0.1, 2.5], dtype=np.float32)):
        self._loss = np.asarray(loss_value, dtype=np.float32)

    def get_loss(self, batch):
        return self._loss

    def get_logits(self, batch):
        n = self._loss.shape[0]
        return np.array([[1.0, 0.0]] * n, dtype=np.float32)

    def get_true_labels(self, batch):
        return np.arange(self._loss.shape[0], dtype=np.int64) % 2


class FakePool:
    @property
    def n_shadow(self):
        return 4

    def get_signals(self, dataset, dataloader_factory, signal_extractor):
        return np.zeros((4, 1, 2), dtype=np.float32)

    def assert_same_training_dataset_size(self, dataset):
        pass


def test_run_mia_from_signals_happy_path(tmp_path):
    mia = LossMIA(FakeWrapper())
    membership = np.array([True, False])
    signals = {"loss": np.array([0.1, 2.5])}

    results = run_mia_audit_from_signals([mia], {"LossMIA": signals}, membership, tmp_path)

    assert set(results) == {"LossMIA"}
    result = results["LossMIA"]
    np.testing.assert_allclose(result.results["mia_scores"], [-0.1, -2.5])
    assert list(result.results["membership"]) == [True, False]
    # The report directory is created.
    assert tmp_path.is_dir()


def test_run_mia_from_signals_scores_match_direct(tmp_path):
    mia = LossMIA(FakeWrapper())
    membership = np.array([True, False])
    signals = {"loss": np.array([0.7, 1.3])}

    results = run_mia_audit_from_signals([mia], {"LossMIA": signals}, membership, tmp_path)
    expected = mia.compute_mia_score_from_signals(**signals)

    np.testing.assert_allclose(results["LossMIA"].results["mia_scores"], expected)


def test_run_mia_from_signals_missing_signal_raises(tmp_path):
    mia = LossMIA(FakeWrapper())

    with pytest.raises(ValueError, match="loss"):
        run_mia_audit_from_signals([mia], {"LossMIA": {}}, np.array([True, False]), tmp_path)


def test_run_mia_from_signals_no_signals_for_mia_raises(tmp_path):
    mia = LossMIA(FakeWrapper())

    with pytest.raises(ValueError, match="LossMIA"):
        run_mia_audit_from_signals([mia], {}, np.array([True, False]), tmp_path)


def test_run_mia_from_signals_extra_signal_raises(tmp_path):
    mia = LossMIA(FakeWrapper())
    signals = {"loss": np.array([0.1]), "bogus": np.array([1.0])}

    with pytest.raises(ValueError, match="bogus"):
        run_mia_audit_from_signals([mia], {"LossMIA": signals}, np.array([True]), tmp_path)


def test_run_mia_from_signals_unfitted_stateful_mia_raises_not_fitted(tmp_path):
    # RMIA is stateful (requires_fitting); scoring from signals reads self.state -> NotFittedError.
    rmia = RMIA(FakeWrapper(), FakePool(), online=False)
    signals = {
        "target_logits": np.zeros((1, 2), dtype=np.float32),
        "shadow_logits": np.zeros((4, 1, 2), dtype=np.float32),
        "labels": np.array([0]),
    }

    with pytest.raises(NotFittedError):
        run_mia_audit_from_signals([rmia], {"RMIA": signals}, np.array([True]), tmp_path)


def test_signal_extractor_property_is_deprecated_and_returns_private():
    extractor = LossExtractor()
    mia = DirectAttackModelMIA(model_wrapper=None, signal_extractor=extractor)  # type: ignore[arg-type]

    with pytest.warns(DeprecationWarning, match="signal_extractor"):
        value = mia.signal_extractor

    assert value is mia._signal_extractor
    assert value is extractor
