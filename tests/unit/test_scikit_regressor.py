# SPDX-FileCopyrightText: 2026 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Regression loss arithmetic with a predictor double."""

from unittest.mock import Mock

import numpy as np

from paname.signal_extraction.model_wrappers.sklearn import ScikitRegressorWrapper, SklearnRegressor


def test_get_loss_returns_squared_error_per_sample():
    model = Mock(spec=SklearnRegressor)
    model.predict.return_value = np.array([2.0, 7.0, 5.0])
    x = np.array([[1.0], [2.0], [3.0]])
    labels = np.array([3.0, 4.0, 5.0])

    losses = ScikitRegressorWrapper(model).get_loss((x, labels))

    np.testing.assert_array_equal(losses, [1.0, 9.0, 0.0])
    model.predict.assert_called_once_with(x)
