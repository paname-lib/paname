# SPDX-FileCopyrightText: 2026 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Common public scoring behaviour, without any model or dataset."""

from copy import deepcopy
from unittest.mock import Mock

import numpy as np
import pytest

from tests.unit.precomputed_mia.cases import ScoreCase, learned_score_case, score_cases


@pytest.fixture(name="score_case", params=[case.name for case in score_cases()] + ["attack-model"])
def fixture_score_case(request: pytest.FixtureRequest) -> ScoreCase:
    if request.param == "attack-model":
        classifier = Mock(spec=["predict_proba"])
        classifier.predict_proba.return_value = np.array([[0.2, 0.8], [0.7, 0.3]])
        return learned_score_case(classifier)
    return next(case for case in score_cases() if case.name == request.param)


def test_scores_match_expected_values_and_shape(score_case: ScoreCase):
    scores = score_case.score(**score_case.signals, **score_case.parameters)

    assert isinstance(scores, np.ndarray)
    assert np.issubdtype(scores.dtype, np.number)
    assert scores.shape == score_case.expected.shape
    np.testing.assert_allclose(scores, score_case.expected, equal_nan=True, atol=1e-12)


def test_repeated_scoring_preserves_signals(score_case: ScoreCase):
    # Shadow masks and calibrated reference ratios are caller-owned arrays too.
    inputs = score_case.signals | {
        name: value for name, value in score_case.parameters.items() if isinstance(value, np.ndarray)
    }
    original = deepcopy(inputs)

    first = score_case.score(**score_case.signals, **score_case.parameters).copy()
    second = score_case.score(**score_case.signals, **score_case.parameters)

    np.testing.assert_array_equal(first, second)
    for name, signal in inputs.items():
        if isinstance(signal, (tuple, list)):
            for actual, expected in zip(signal, original[name], strict=True):
                np.testing.assert_array_equal(actual, expected)
        else:
            np.testing.assert_array_equal(signal, original[name])
