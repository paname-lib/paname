# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Self-registration of MIAs.

Each MIA declares its CLI name, default kwargs and runtime dependencies via
:func:`register_mia` decorators on its own class. The CLI walks
:data:`MIA_REGISTRY` instead of hard-coding a name → class table.

Multiple registrations on the same class are allowed (and expected) for
parametric MIAs such as :class:`ScoreMIA` or :class:`CalibratedLikelihoodMIA`,
which expose several CLI variants sharing one implementation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from paname.extraction_techniques.mia.base import AbstractMIA


@dataclass(frozen=True)
class MIAEntry:
    mia_class: type[AbstractMIA]
    kwargs: dict[str, Any] = field(default_factory=dict)
    requires_shadow_pool: bool = False
    requires_reference_model: bool = False


MIA_REGISTRY: dict[str, MIAEntry] = {}


def register_mia(
    name: str,
    /,
    *,
    requires_shadow_pool: bool = False,
    requires_reference_model: bool = False,
    **kwargs: Any,
):
    """Class decorator: register ``cls`` under ``name`` with given default kwargs.

    ``requires_shadow_pool`` / ``requires_reference_model`` declare runtime
    dependencies the CLI must inject at instantiation. Stack the decorator to
    register the same class under several CLI names with different kwargs.
    """

    def decorator(cls: type[AbstractMIA]) -> type[AbstractMIA]:
        if name in MIA_REGISTRY:
            raise ValueError(f"MIA name {name!r} is already registered to {MIA_REGISTRY[name].mia_class.__name__}.")
        MIA_REGISTRY[name] = MIAEntry(
            mia_class=cls,
            kwargs=kwargs,
            requires_shadow_pool=requires_shadow_pool,
            requires_reference_model=requires_reference_model,
        )
        return cls

    return decorator
