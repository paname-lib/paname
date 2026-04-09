# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

"""Membership inference attacks."""

from paname.extraction_techniques.mia.lira import LiRA
from paname.extraction_techniques.mia.loss import LossMIA
from paname.extraction_techniques.mia.min_k_prob import MinKProbMIA
from paname.extraction_techniques.mia.noise_label_only import NoiseLabelOnlyMIA
from paname.extraction_techniques.mia.perplexity import PerplexityMIA
from paname.extraction_techniques.mia.reference_based import ReferenceBasedMIA
from paname.extraction_techniques.mia.rmia import RMIA
from paname.extraction_techniques.mia.shokri2017 import DirectAttackModelMIA, ShadowAttackModelMIA
from paname.extraction_techniques.mia.zlib import ZlibMIA


__all__ = [
    "LiRA",
    "LossMIA",
    "MinKProbMIA",
    "NoiseLabelOnlyMIA",
    "PerplexityMIA",
    "ReferenceBasedMIA",
    "RMIA",
    "DirectAttackModelMIA",
    "ShadowAttackModelMIA",
    "ZlibMIA",
]
