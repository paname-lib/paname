# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

from abc import ABC
from typing import Any


class WrappedTargetModel(ABC):

    def __init__(self, model: Any):
        self.model = model
        self.shadow_trainer = None
