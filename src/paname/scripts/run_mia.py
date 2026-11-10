# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Backward-compatible re-exports of the historical ``paname.scripts.run_mia`` module.

The CLI was reorganized so that ``run-mia`` / ``list-mias`` / ``list-use-cases``
became the ``paname mia run`` / ``paname mia list`` / ``paname mia use-cases``
subcommands. This module keeps the old symbol names importable.
"""

from paname.scripts import main
from paname.scripts.mia import (
    FILTERED_PANAME_USE_CASE_REGISTRY,
    MIA_REGISTRY,
    PANAME_USE_CASE_REGISTRY,
    MIAName,
    MiaRegistry,
    PanameUseCaseName,
    logger,
)
from paname.scripts.mia import (
    list_techniques as list_mias,
)
from paname.scripts.mia import (
    run as run_mia_cli,
)
from paname.scripts.mia import (
    use_cases as list_paname_use_cases,
)


__all__ = [
    "FILTERED_PANAME_USE_CASE_REGISTRY",
    "MIA_REGISTRY",
    "MIAName",
    "MiaRegistry",
    "PANAME_USE_CASE_REGISTRY",
    "PanameUseCaseName",
    "list_mias",
    "list_paname_use_cases",
    "logger",
    "main",
    "run_mia_cli",
]


if __name__ == "__main__":
    main()
