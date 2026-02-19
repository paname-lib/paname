# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

from dataclasses import dataclass
from typing import Any


@dataclass(slots=True)
class MIATags:
    """Tags for the inference attack
    NOTE: for reference see https://github.com/scikit-learn/scikit-learn/blob/d3898d9d5/sklearn/utils/_tags.py#L186
    TODO: Do we want to do pydantic schema instead ?
    """

    inference_attack_type: str = "MIA"
    requires_fit: bool = True
    supports_fit_predict: bool = False
    requires_shadow_models: bool = False
    supports_compute_mia_score_per_batch: bool = True


def get_tags(mia: Any) -> MIATags:
    """Get membership inference attack tags."""

    if not hasattr(mia, "__paname_tags__"):
        raise AttributeError("Could not get paname tags for inference attack: missing __paname_tags__().")

    tags = mia.__paname_tags__()

    if not isinstance(tags, MIATags):
        raise TypeError(f"Expected __paname_tags__() to return MIATags, got {type(tags).__name__}.")

    return tags
