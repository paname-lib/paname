# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Basic attack-logic tests for attack-model MIAs on precomputed signals and DirectAttackModelMIA."""

import logging

import numpy as np
from sklearn.linear_model import LogisticRegression

from paname.extraction_techniques.mia.attack_model import AbstractAttackModelMIA, DirectAttackModelMIA
from paname.io.sklearn import make_dataloader_builder_sklearn, make_mia_dataset_sklearn
from paname.signal_extraction.extractors import LogitsExtractor
from paname.signal_extraction.model_wrappers.base import LogitsModelWrapper
from paname.typing import ArraySignalBatch, ScikitBatch


class _DummyLogitsWrapper(LogitsModelWrapper[ScikitBatch]):
    """Minimal LogitsModelWrapper returning the batch feature matrix as logits."""

    def get_logits(self, batch: ScikitBatch) -> ArraySignalBatch:
        x, _ = batch
        return np.asarray(x, dtype=np.float64)


def _fitted_classifier():
    """Return a small, deterministic fitted binary classifier and its features."""
    x = np.array(
        [
            [0.0, 0.1],
            [0.2, 0.1],
            [0.1, 0.0],
            [5.0, 5.1],
            [5.2, 4.9],
            [5.0, 5.0],
        ]
    )
    y = np.array([0, 0, 0, 1, 1, 1])
    clf = LogisticRegression(max_iter=1000)
    clf.fit(x, y)
    return clf, x


def test_score_is_membership_probability():
    clf, x = _fitted_classifier()
    scores = AbstractAttackModelMIA.compute_mia_score_from_signals(target_signals=x, binary_classifier=clf)  # type: ignore

    expected = clf.predict_proba(x)[:, 1]
    assert isinstance(scores, np.ndarray)
    assert scores.shape == (len(x),)
    np.testing.assert_allclose(scores, expected, rtol=1e-6)


def test_flattening_of_multi_dim_signals():
    # Per-sample signals of shape (1, 2) must be flattened to the same feature
    # matrix as the plain (2,) ones before predict_proba.
    clf, x = _fitted_classifier()
    reshaped = x.reshape(len(x), 1, 2)

    scores = AbstractAttackModelMIA.compute_mia_score_from_signals(target_signals=reshaped, binary_classifier=clf)  # type: ignore

    expected = clf.predict_proba(x)[:, 1]
    np.testing.assert_allclose(scores, expected, rtol=1e-6)


def test_scores_are_probabilities_in_unit_range():
    clf, x = _fitted_classifier()
    scores = AbstractAttackModelMIA.compute_mia_score_from_signals(target_signals=x, binary_classifier=clf)  # type: ignore

    assert np.all(scores >= 0.0)
    assert np.all(scores <= 1.0)


def test_direct_attack_model_fit_and_score_disjoint_datasets(caplog):
    cal_members = np.array([[5.0, 5.1], [5.2, 4.9], [5.0, 5.0]])
    cal_non_members = np.array([[0.0, 0.1], [0.2, 0.1], [0.1, 0.0]])
    cal_dataset = make_mia_dataset_sklearn(
        X_train=cal_members,
        y_train=np.ones(len(cal_members), dtype=int),
        X_test=cal_non_members,
        y_test=np.zeros(len(cal_non_members), dtype=int),
    )

    audit_members = np.array([[4.8, 5.2], [5.3, 4.7], [4.9, 5.1]])
    audit_non_members = np.array([[0.3, 0.2], [-0.1, 0.2], [0.2, -0.1]])
    audit_dataset = make_mia_dataset_sklearn(
        X_train=audit_members,
        y_train=np.ones(len(audit_members), dtype=int),
        X_test=audit_non_members,
        y_test=np.zeros(len(audit_non_members), dtype=int),
    )

    dataloader_builder = make_dataloader_builder_sklearn()
    mia = DirectAttackModelMIA(_DummyLogitsWrapper(), LogitsExtractor())

    with caplog.at_level(logging.WARNING, logger="paname"):
        mia.fit_mia(cal_dataset, dataloader_builder)
    assert "disjoint" in caplog.text

    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="paname"):
        scores = mia.compute_mia_score(audit_dataset, dataloader_builder)

    assert isinstance(scores, np.ndarray)
    assert scores.shape == (len(audit_dataset),)
    assert np.all((scores >= 0.0) & (scores <= 1.0))
    assert not any(record.levelno >= logging.WARNING for record in caplog.records)


def test_direct_attack_model_warns_when_evaluated_on_fit_dataset(caplog):
    members = np.array([[5.0, 5.1], [5.2, 4.9], [5.0, 5.0]])
    non_members = np.array([[0.0, 0.1], [0.2, 0.1], [0.1, 0.0]])
    fit_dataset = make_mia_dataset_sklearn(
        X_train=members,
        y_train=np.ones(len(members), dtype=int),
        X_test=non_members,
        y_test=np.zeros(len(non_members), dtype=int),
    )
    duplicate_dataset = make_mia_dataset_sklearn(
        X_train=members.copy(),
        y_train=np.ones(len(members), dtype=int),
        X_test=non_members.copy(),
        y_test=np.zeros(len(non_members), dtype=int),
    )

    dataloader_builder = make_dataloader_builder_sklearn()
    mia = DirectAttackModelMIA(_DummyLogitsWrapper(), LogitsExtractor())
    mia.fit_mia(fit_dataset, dataloader_builder)

    for eval_dataset in (fit_dataset, duplicate_dataset):
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="paname"):
            mia.compute_mia_score(eval_dataset, dataloader_builder)
        assert any(
            record.levelno == logging.WARNING and "same data used in fit_mia" in record.message
            for record in caplog.records
        )
