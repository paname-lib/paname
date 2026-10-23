# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Basic attack-logic tests for the Shokri attack-model on precomputed signals."""

import numpy as np
from sklearn.linear_model import LogisticRegression

from paname.extraction_techniques.mia.shokri2017 import AbstractAttackModelMIA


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
