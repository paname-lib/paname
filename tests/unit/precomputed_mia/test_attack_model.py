# SPDX-FileCopyrightText: 2026 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Learned scoring uses a classifier double, without training a model."""

from unittest.mock import Mock

import numpy as np
import pytest

from paname.extraction_techniques.mia.attack_model import AbstractAttackModelMIA
from paname.signal_extraction.model_wrappers.sklearn import SklearnClassifier


@pytest.mark.parametrize("shape", [(2,), (2, 1), (2, 1, 1)])
def test_flattening_preserves_sample_order_and_selects_membership_probability(shape):
    classifier = Mock(spec=SklearnClassifier)
    classifier.predict_proba.return_value = np.array([[0.2, 0.8], [0.7, 0.3]])
    signals = np.array([3.0, 7.0]).reshape(shape)

    scores = AbstractAttackModelMIA.compute_mia_score_from_signals(signals, classifier)

    np.testing.assert_array_equal(scores, [0.8, 0.3])
    classifier.predict_proba.assert_called_once()
    np.testing.assert_array_equal(classifier.predict_proba.call_args.args[0], [[3.0], [7.0]])


def test_multidimensional_features_are_flattened_per_sample():
    classifier = Mock(spec=SklearnClassifier)
    classifier.predict_proba.return_value = np.array([[0.2, 0.8], [0.7, 0.3]])
    signals = np.arange(8, dtype=float).reshape(2, 2, 2)

    AbstractAttackModelMIA.compute_mia_score_from_signals(signals, classifier)

    np.testing.assert_array_equal(classifier.predict_proba.call_args.args[0], [[0, 1, 2, 3], [4, 5, 6, 7]])
