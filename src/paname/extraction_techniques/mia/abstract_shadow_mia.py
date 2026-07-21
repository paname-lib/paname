# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense


from abc import ABC

from paname.extraction_techniques.mia.base import AbstractMIA
from paname.extraction_techniques.mia.shadow_models.local_model import LocalModelShadowModelPool
from paname.typing import BatchT, ModelWrapperT


class AbstractShadowMIA(AbstractMIA[ModelWrapperT, BatchT], ABC):
    """Abstract MIA that requires Shadow Model Pool.

    Parameters
    ----------
    model_wrapper : ModelWrapperT
        The target model or model wrapper which conformity we want to assess.
    shadow_model_pool : LocalModelShadowModelPool
        The pool of shadow models.
    """

    def __init__(self, model_wrapper: ModelWrapperT, shadow_model_pool: LocalModelShadowModelPool):
        AbstractMIA.__init__(self, model_wrapper)
        self.shadow_model_pool = shadow_model_pool
