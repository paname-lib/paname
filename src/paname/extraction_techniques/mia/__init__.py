# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Membership inference attacks.

Each concrete attack is re-exported at the package top level, so that users can
``from paname.extraction_techniques.mia import LiRA`` rather than reaching into
per-attack modules. Base classes and internal plumbing are not re-exported.
"""

from paname.extraction_techniques.mia.attack_model import AttackModelWithShadowModelsMIA, DirectAttackModelMIA
from paname.extraction_techniques.mia.gradient import GradientMIA
from paname.extraction_techniques.mia.hop_skip_jump import MultiTargetHSJA
from paname.extraction_techniques.mia.lira import LiRA
from paname.extraction_techniques.mia.loss import LossMIA
from paname.extraction_techniques.mia.min_k_prob import MinKProbMIA
from paname.extraction_techniques.mia.neighborhood import NeighborhoodMIA
from paname.extraction_techniques.mia.noise_label_only import NoiseLabelOnlyMIA
from paname.extraction_techniques.mia.perplexity import PerplexityMIA
from paname.extraction_techniques.mia.reference_based import ReferenceBasedMIA
from paname.extraction_techniques.mia.rmia import RMIA
from paname.extraction_techniques.mia.zlib import ZlibMIA


__all__ = [
    "AttackModelWithShadowModelsMIA",
    "DirectAttackModelMIA",
    "GradientMIA",
    "LiRA",
    "LossMIA",
    "MinKProbMIA",
    "MultiTargetHSJA",
    "NeighborhoodMIA",
    "NoiseLabelOnlyMIA",
    "PerplexityMIA",
    "ReferenceBasedMIA",
    "RMIA",
    "ZlibMIA",
]
