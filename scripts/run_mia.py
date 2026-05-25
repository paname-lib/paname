# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

import logging
from pathlib import Path
from typing import Literal

import tyro

from paname.config import _CACHE_PATH

# Importing the mia package runs every @register_mia decorator and populates
# MIA_REGISTRY. Do not remove this import — it is the discovery step.
from paname.extraction_techniques.mia import MIA_REGISTRY  # noqa: F401
from paname.mia_runner import run_mia_audit
from paname.reporting.report import generate_mia_report
from use_cases.cifar10_mobilenet import ONNX_IMAGE_CLASSIFIER_CIFAR10, TORCH_IMAGE_CLASSIFIER_CIFAR10
from use_cases.gpt2_imdb import GPT2_IMDB
from use_cases.gpt2_wikitext import GPT2_WIKITEXT
from use_cases.ministrallm_fineweb_hf_lm import MINISTRAL_FINEWEB_HF
from use_cases.pythia_mimir import PYTHIA_MIMIR_PILE_13_0_8
from use_cases.sklearn_classifier_synthetic import SKLEARN_CLASSIFIER_SYNTHETIC
from use_cases.sklearn_regressor_synthetic import SKLEARN_REGRESSOR_SYNTHETIC


try:
    from use_cases.ministrallm_fineweb_gguf import MINISTRAL_FINEWEB_GGUF
except ImportError:
    MINISTRAL_FINEWEB_GGUF = None
try:
    from use_cases.ministrallm_fineweb_safetensors import MINISTRAL_FINEWEB_SAFETENSORS
except ImportError:
    MINISTRAL_FINEWEB_SAFETENSORS = None

logger = logging.getLogger(name="paname")

## Registry of use cases (MIAs self-register via @register_mia, see paname.extraction_techniques.mia)
# TODO leverage tyro for mia and/or use-cases parameters ?

# Built dynamically from MIA_REGISTRY so adding a new @register_mia entry is the
# only edit required. Sorted so tyro's --help listing is stable.
MIAName = Literal[tuple(sorted(MIA_REGISTRY))]  # type: ignore[valid-type]

PanameUseCaseName = Literal[
    "GPT2_WIKITEXT",
    "GPT2_IMDB",
    "SKLEARN_CLASSIFIER_SYNTHETIC",
    "SKLEARN_REGRESSOR_SYNTHETIC",
    "TORCH_IMAGE_CLASSIFIER_CIFAR10",
    "ONNX_IMAGE_CLASSIFIER_CIFAR10",
    "MINISTRAL_FINEWEB_HF",
    "MINISTRAL_FINEWEB_SAFETENSORS",
    "MINISTRAL_FINEWEB_GGUF",
    "PYTHIA_MIMIR_PILE_13_0_8",
]

PANAME_USE_CASE_REGISTRY = {
    "GPT2_WIKITEXT": GPT2_WIKITEXT,
    "GPT2_IMDB": GPT2_IMDB,
    "SKLEARN_CLASSIFIER_SYNTHETIC": SKLEARN_CLASSIFIER_SYNTHETIC,
    "SKLEARN_REGRESSOR_SYNTHETIC": SKLEARN_REGRESSOR_SYNTHETIC,
    "TORCH_IMAGE_CLASSIFIER_CIFAR10": TORCH_IMAGE_CLASSIFIER_CIFAR10,
    "ONNX_IMAGE_CLASSIFIER_CIFAR10": ONNX_IMAGE_CLASSIFIER_CIFAR10,
    "MINISTRAL_FINEWEB_HF": MINISTRAL_FINEWEB_HF,
    "MINISTRAL_FINEWEB_SAFETENSORS": MINISTRAL_FINEWEB_SAFETENSORS,
    "MINISTRAL_FINEWEB_GGUF": MINISTRAL_FINEWEB_GGUF,
    "PYTHIA_MIMIR_PILE_13_0_8": PYTHIA_MIMIR_PILE_13_0_8,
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


def list_mias() -> None:
    """List all possible MIAs.
    Note that MIAs are not necessary compatible with the use-case."""
    for mia_name in MIA_REGISTRY:
        print(mia_name)


def run_mia_cli(
    use_case_name: PanameUseCaseName,
    mias: list[MIAName] | None = None,
    output_dir: Path = Path("output/reports/cli"),
) -> None:
    """

    Note: ShadowModelPool should be a singleton
    """

    if mias is None:
        mias = ["Loss"]

    # Load use-case from registered
    use_case = FILTERED_PANAME_USE_CASE_REGISTRY[use_case_name]
    model_wrapper = use_case.model_wrapper_factory()
    shadow_model_pool = None
    reference_model_wrapper = None
    if use_case.shadow_model_pool_factory is not None and use_case.calibration_dataset_factory is not None:
        shadow_dataset = use_case.calibration_dataset_factory()
        shadow_model_pool = use_case.shadow_model_pool_factory(shadow_dataset, _CACHE_PATH / use_case_name)
    if any(MIA_REGISTRY[m].requires_reference_model for m in mias):
        if use_case.reference_model_wrapper_factory is None:
            raise ValueError(
                f"Use case {use_case_name} does not define a reference model, "
                "but at least one selected MIA requires one."
            )
        reference_model_wrapper = use_case.reference_model_wrapper_factory()
    target_model_name = use_case.target_model_name

    # Instanciate all mias. Dependencies are declared by each MIA via
    # @register_mia and injected here — no per-class branches.
    mia_list = []
    for mia_name in mias:
        entry = MIA_REGISTRY[mia_name]
        run_mia_kwargs = dict(entry.kwargs)
        if entry.requires_shadow_pool:
            run_mia_kwargs["shadow_model_pool"] = shadow_model_pool
        if entry.requires_reference_model:
            run_mia_kwargs["reference_model_wrapper"] = reference_model_wrapper

        mia = entry.mia_class(model_wrapper, **run_mia_kwargs)  # type: ignore
        mia_list.append(mia)

    mia_results_dict = run_mia_audit(use_case=use_case, mia_list=mia_list, output_dir=output_dir)

    generate_mia_report(
        results=mia_results_dict,
        output_dir=output_dir,
        title=f"MIA Report — run {use_case_name} with mias {', '.join(mias) }",
        target_model_name=target_model_name,
    )


if __name__ == "__main__":
    tyro.extras.subcommand_cli_from_dict(
        {
            "list-use-cases": list_paname_use_cases,
            "list-mias": list_mias,
            "run-mia": run_mia_cli,
        }
    )
