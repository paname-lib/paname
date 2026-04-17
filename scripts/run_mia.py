# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

from pathlib import Path
from typing import Any, Literal, TypeVar

import tyro

from paname.config import _CACHE_PATH
from paname.extraction_techniques.mia.abstract_onoff_shadow_mia import AbstractONOFFShadowMIA
from paname.extraction_techniques.mia.abstract_shadow_mia import AbstractShadowMIA
from paname.extraction_techniques.mia.base import AbstractMIA, BatchT
from paname.extraction_techniques.mia.lira import LiRA
from paname.extraction_techniques.mia.loss import LossMIA
from paname.extraction_techniques.mia.min_k_prob import MinKProbMIA
from paname.extraction_techniques.mia.neighborhood import NeighborhoodMIA
from paname.extraction_techniques.mia.noise_label_only import NoiseLabelOnlyMIA
from paname.extraction_techniques.mia.perplexity import PerplexityMIA
from paname.extraction_techniques.mia.reference_based import ReferenceBasedMIA
from paname.extraction_techniques.mia.rmia import RMIA
from paname.extraction_techniques.mia.shokri2017 import DirectAttackModelMIA, ShadowAttackModelMIA
from paname.extraction_techniques.mia.zlib import ZlibMIA
from paname.mia_runner import run_mia_audit
from paname.reporting.report import generate_mia_report
from paname.signal_extraction.extractors import LogitsExtractor
from paname.use_cases.cifar10_mobilenet import ONNX_IMAGE_CLASSIFIER_CIFAR10, TORCH_IMAGE_CLASSIFIER_CIFAR10
from paname.use_cases.gpt2_imdb import GPT2_IMDB
from paname.use_cases.gpt2_wikitext import GPT2_WIKITEXT
from paname.use_cases.sklearn_classifier_synthetic import SKLEARN_CLASSIFIER_SYNTHETIC
from paname.use_cases.sklearn_regressor_synthetic import SKLEARN_REGRESSOR_SYNTHETIC
from paname.use_cases.openml_credit_g import OPENML_CREDIT_G

ModelWrapperT = TypeVar("ModelWrapperT")

## Registry
# Registry of use-cases & MIAs
# TODO leverage tyro for mia and/or use-cases parameters ?
# TODO define registry automatically from files ?

MIAName = Literal[
    # Simple score based attacks
    "Loss",
    # Simple score based attacks (LLM only)
    "Perplexity",
    "Z-lib",
    "Min-k-prob",
    # Perturbation based
    "NoiseLabelOnly",
    # Attack Model (w Shadow Models)
    "direct-attack-model",
    "shadow-attack-model",
    # Likelihood test (w Shadow Models)
    "LiRA",
    "RMIA",
    "Neighborhood",
    # Reference-based
    "Reference-based",
]

MiaRegistry = dict[MIAName, tuple[type[AbstractMIA[ModelWrapperT, BatchT]], dict[str, Any]]]
MIA_REGISTRY: MiaRegistry = {
    "Loss": (LossMIA, {}),
    "Perplexity": (PerplexityMIA, {}),
    "Z-lib": (ZlibMIA, {}),
    "Min-k-prob": (MinKProbMIA, {"k": 10}),
    "NoiseLabelOnly": (NoiseLabelOnlyMIA, {}),
    "direct-attack-model": (DirectAttackModelMIA, {"signal_extractor": LogitsExtractor()}),
    "shadow-attack-model": (ShadowAttackModelMIA, {"signal_extractor": LogitsExtractor()}),
    "LiRA": (LiRA, {}),
    "RMIA": (RMIA, {}),
    "Neighborhood": (NeighborhoodMIA, {}),
    "Reference-based": (ReferenceBasedMIA, {}),
}

PanameUseCaseName = Literal[
    "GPT2_WIKITEXT",
    "GPT2_IMDB",
    "SKLEARN_CLASSIFIER_SYNTHETIC",
    "SKLEARN_REGRESSOR_SYNTHETIC",
    "TORCH_IMAGE_CLASSIFIER_CIFAR10",
    "ONNX_IMAGE_CLASSIFIER_CIFAR10",
    "OPENML_CREDIT_G"
]
PANAME_USE_CASE_REGISTRY = {
    "GPT2_WIKITEXT": GPT2_WIKITEXT,
    "GPT2_IMDB": GPT2_IMDB,
    "SKLEARN_CLASSIFIER_SYNTHETIC": SKLEARN_CLASSIFIER_SYNTHETIC,
    "SKLEARN_REGRESSOR_SYNTHETIC": SKLEARN_REGRESSOR_SYNTHETIC,
    "TORCH_IMAGE_CLASSIFIER_CIFAR10": TORCH_IMAGE_CLASSIFIER_CIFAR10,
    "ONNX_IMAGE_CLASSIFIER_CIFAR10": ONNX_IMAGE_CLASSIFIER_CIFAR10,
    "OPENML_CREDIT_G": OPENML_CREDIT_G,
}


## CLI


def list_paname_use_cases() -> None:
    """List all available use cases and exit."""
    for use_case_name in PANAME_USE_CASE_REGISTRY:
        print(use_case_name)


def list_mias() -> None:
    """List all possible MIAs.
    Note that MIAs are not necessary compatible with the use-case."""
    for mia_name in MIA_REGISTRY:
        print(mia_name)


def run_mia_cli(
    use_case_name: PanameUseCaseName,
    mias: list[MIAName] = ["Loss"],
    output_dir: Path = Path("output/reports/cli"),
) -> None:
    """

    Note: ShadowModelPool should be a singleton
    """

    # Load use-case from registered
    use_case = PANAME_USE_CASE_REGISTRY[use_case_name]
    model_wrapper = use_case.model_wrapper_factory()
    shadow_model_pool = None
    reference_model_wrapper = None
    if use_case.shadow_model_pool_factory is not None and use_case.calibration_dataset_factory is not None:
        shadow_dataset = use_case.calibration_dataset_factory()
        shadow_model_pool = use_case.shadow_model_pool_factory(shadow_dataset, _CACHE_PATH / use_case_name)
    if "Reference-based" in mias:
        if use_case.reference_model_wrapper_factory is None:
            raise ValueError(
                f"Use case {use_case_name} does not define a reference model, "
                "so it cannot run the Reference-based MIA."
            )
        reference_model_wrapper = use_case.reference_model_wrapper_factory()
    target_model_name = use_case.target_model_name

    # Attack-model MIAs require a calibration set disjoint from the audit set;
    # they leak if shadow training overlaps the audit records.
    attack_model_mias: set[MIAName] = {"direct-attack-model", "shadow-attack-model"}
    if use_case.shadow_training_mode == "transductive":
        incompatible = [m for m in mias if m in attack_model_mias]
        if incompatible:
            raise ValueError(
                f"MIAs {incompatible} require shadow_training_mode='holdout' but use case "
                f"{use_case_name!r} was built with shadow_training_mode='transductive'. "
                f"Use LiRA or RMIA instead, or rebuild the use case in holdout mode."
            )

    # Instanciate all mias
    mia_list = []
    for mia_name in mias:
        mia_class, mia_kwargs = MIA_REGISTRY[mia_name]
        run_mia_kwargs = mia_kwargs.copy()

        if use_case.shadow_training_mode == "transductive":
            # RMIA and LiRA handle transductive mode
            if issubclass(mia_class, AbstractONOFFShadowMIA):
                run_mia_kwargs["online"] = True

        # Append ShadowModelPool if mia needs it
        if issubclass(mia_class, AbstractShadowMIA):
            run_mia_kwargs["shadow_model_pool"] = shadow_model_pool
        if mia_class is ReferenceBasedMIA:
            run_mia_kwargs["reference_model_wrapper"] = reference_model_wrapper

        mia = mia_class(model_wrapper, **run_mia_kwargs)  # type: ignore
        mia_list.append(mia)

    mia_results_dict = run_mia_audit(use_case=use_case, mia_list=mia_list, output_dir=output_dir, transductive=use_case.shadow_training_mode == "transductive")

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
