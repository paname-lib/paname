# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

import numpy as np
import pytest

from paname.extraction_techniques.mia.gaussian_calibration import estimate_gaussian_shadow_distribution


def test_estimate_gaussian_shadow_distribution_raises_on_zero_count():
    shadow_scores = np.array([[0.1, 0.2], [0.3, 0.4]])
    mask = np.array([[True, False], [True, False]])

    with pytest.raises(ValueError, match="zero contributing shadow models"):
        estimate_gaussian_shadow_distribution(shadow_scores, mask)
