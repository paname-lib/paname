# SPDX-FileCopyrightText: 2026 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Discover applicable attacks and starting use cases without loading a model.

For the optional notebook view, import GuidanceWizard from paname.guidance.notebook.
"""

from paname.guidance.recommendations import suggest_attacks, suggest_use_cases
from paname.guidance.taxonomy import ModelProfile, ProfileInput


__all__ = ["ModelProfile", "ProfileInput", "suggest_attacks", "suggest_use_cases"]
