# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Membership inference attacks.

Importing this package eagerly imports every concrete MIA module so that
their ``@register_mia`` decorators populate :data:`MIA_REGISTRY` before any
CLI / runner code inspects it.

The :class:`CalibratedLikelihoodMIA` variants (LiRA, RMIA) cannot be
registered at class-definition time because the strategy modules
(:mod:`gaussian_calibration`, :mod:`ratio_calibration`) themselves import
``CalibrationState`` from the MIA module — registering them here, after the
class and its strategies are both fully imported, avoids the cycle.
"""

from paname.extraction_techniques.mia import (  # noqa: F401  (import for side-effect)
    neighborhood,
    noise_label_only,
    reference_based,
    score_mia,
    shokri2017,
)
from paname.extraction_techniques.mia.calibrated_likelihood_mia import CalibratedLikelihoodMIA
from paname.extraction_techniques.mia.gaussian_calibration import GaussianCalibration
from paname.extraction_techniques.mia.ratio_calibration import RatioCalibration
from paname.extraction_techniques.mia.registry import MIA_REGISTRY, MIAEntry, register_mia  # noqa: F401


register_mia("LiRA", requires_shadow_pool=True, calibration_strategy=GaussianCalibration(), name="LiRA")(
    CalibratedLikelihoodMIA
)
register_mia("RMIA", requires_shadow_pool=True, calibration_strategy=RatioCalibration(), name="RMIA")(
    CalibratedLikelihoodMIA
)
