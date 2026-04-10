# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense


from abc import ABC
from typing import TypeVar

from paname.extraction_techniques.mia.base import AbstractMIA
from paname.extraction_techniques.mia.shadow_models.local_model import LocalModelShadowModelPool
from paname.signal_extraction.model_wrappers.base import AbstractModelWrapper


BatchT = TypeVar("BatchT")


class AbstractShadowMIA(AbstractMIA[BatchT], ABC):
    """Abstract MIA that requires Shadow Model Pool.

    Parameters
    ----------
    model_wrapper : AbstractModelWrapper
        The target model or model wrapper which conformity we want to assess.
    shadow_model_pool : LocalModelShadowModelPool
        The pool of shadow models.
    """

    def __init__(self, model_wrapper: AbstractModelWrapper, shadow_model_pool: LocalModelShadowModelPool):
        AbstractMIA.__init__(self, model_wrapper)
        self.shadow_model_pool = shadow_model_pool
