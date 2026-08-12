# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

import logging
from pathlib import Path
from typing import Any, Literal, TypeVar

import tyro

from paname.aia_runner import run_aia_audit
from paname.config import _CACHE_PATH
from paname.extraction_techniques.aia.base import AbstractAIA, BatchT
from paname.extraction_techniques.aia.csmia import CSMIA
from use_cases.torch_adult import TORCH_ADULT


logger = logging.getLogger(name="paname")

ModelWrapperT = TypeVar("ModelWrapperT")

AIAName = Literal[
    # Simple score based attacks (LLM only)
    "CSMIA",
]

MiaRegistry = dict[AIAName, tuple[type[AbstractAIA[ModelWrapperT, BatchT]], dict[str, Any]]]
AIA_REGISTRY: MiaRegistry = {
    "CSMIA": (CSMIA, {}),
}

PanameUseCaseName = Literal["TORCH_ADULT",]

PANAME_USE_CASE_REGISTRY = {
    "TORCH_ADULT": TORCH_ADULT,
}

FILTERED_PANAME_USE_CASE_REGISTRY = {}

for k, v in PANAME_USE_CASE_REGISTRY.items():
    if v is None:
        logger.warning("Use case '%s' not available due to missing dependency, check install section if needed", k)
    else:
        FILTERED_PANAME_USE_CASE_REGISTRY[k] = v


## CLI
def list_paname_use_cases() -> None:
    """List all available use cases and exit."""
    for use_case_name in FILTERED_PANAME_USE_CASE_REGISTRY:
        print(use_case_name)


def list_aias() -> None:
    """List all possible AIAs.
    Note that AIAs are not necessary compatible with the use-case."""
    for aia_name in AIA_REGISTRY:
        print(aia_name)


def run_aia_cli(
    use_case_name: PanameUseCaseName,
    aias: list[AIAName] | None = None,
    output_dir: Path = Path("output/reports/cli"),
) -> None:
    """

    Note: ShadowModelPool should be a singleton
    """

    if aias is None:
        aias = ["Loss"]

    # Load use-case from registered
    use_case = FILTERED_PANAME_USE_CASE_REGISTRY[use_case_name]
    model_wrapper = use_case.model_wrapper_factory()
    shadow_model_pool = None
    reference_model_wrapper = None
    target_model_name = use_case.target_model_name

    # Instanciate all aias
    aia_list = []
    for aia_name in aias:
        aia_class, aia_kwargs = AIA_REGISTRY[aia_name]
        run_aia_kwargs = aia_kwargs.copy()

        aia = aia_class(model_wrapper, **run_aia_kwargs)  # type: ignore
        aia_list.append(aia)

    aia_results_dict = run_aia_audit(use_case=use_case, aia_list=aia_list, output_dir=output_dir)


if __name__ == "__main__":
    tyro.extras.subcommand_cli_from_dict(
        {
            "list-use-cases": list_paname_use_cases,
            "list-aias": list_aias,
            "run-aia": run_aia_cli,
        }
    )
