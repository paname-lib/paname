# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

import logging
from pathlib import Path
from typing import Any, Literal, TypeVar

import tyro

from paname.config import _CACHE_PATH
from functools import partial

from paname.extraction_techniques.mia import scores
from paname.extraction_techniques.mia.abstract_shadow_mia import AbstractShadowMIA
from paname.extraction_techniques.mia.base import AbstractMIA, BatchT
from paname.extraction_techniques.mia.calibrated_likelihood_mia import CalibratedLikelihoodMIA
from paname.extraction_techniques.mia.gaussian_calibration import GaussianCalibration
from paname.extraction_techniques.mia.neighborhood import NeighborhoodMIA
from paname.extraction_techniques.mia.noise_label_only import NoiseLabelOnlyMIA
from paname.extraction_techniques.mia.ratio_calibration import RatioCalibration
from paname.extraction_techniques.mia.reference_based import ReferenceBasedMIA
from paname.extraction_techniques.mia.score_mia import ScoreMIA
from paname.extraction_techniques.mia.shokri2017 import DirectAttackModelMIA, ShadowAttackModelMIA
from paname.mia_runner import run_mia_audit
from paname.reporting.report import generate_mia_report
from paname.signal_extraction.extractors import LogitsExtractor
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
    # Reference-free score-based attacks: a name → (ScoreMIA, score_fn) pair.
    # Add a new one by writing a function in paname.extraction_techniques.mia.scores
    # and a single line here.
    "Loss": (ScoreMIA, {"score_fn": scores.loss, "name": "Loss"}),
    "Perplexity": (ScoreMIA, {"score_fn": scores.perplexity, "name": "Perplexity"}),
    "Z-lib": (ScoreMIA, {"score_fn": scores.zlib_ratio, "name": "Z-lib"}),
    "Min-k-prob": (ScoreMIA, {"score_fn": partial(scores.min_k_logprob, k=10), "name": "Min-k-prob"}),
    "NoiseLabelOnly": (NoiseLabelOnlyMIA, {}),
    "direct-attack-model": (DirectAttackModelMIA, {"signal_extractor": LogitsExtractor()}),
    "shadow-attack-model": (ShadowAttackModelMIA, {"signal_extractor": LogitsExtractor()}),
    # Calibrated-likelihood attacks: one CalibratedLikelihoodMIA + a strategy.
    # Add a new variant by writing a CalibrationStrategy and one registry line.
    "LiRA": (CalibratedLikelihoodMIA, {"calibration_strategy": GaussianCalibration(), "name": "LiRA"}),
    "RMIA": (CalibratedLikelihoodMIA, {"calibration_strategy": RatioCalibration(), "name": "RMIA"}),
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
    if "Reference-based" in mias:
        if use_case.reference_model_wrapper_factory is None:
            raise ValueError(
                f"Use case {use_case_name} does not define a reference model, "
                "so it cannot run the Reference-based MIA."
            )
        reference_model_wrapper = use_case.reference_model_wrapper_factory()
    target_model_name = use_case.target_model_name

    # Instanciate all mias
    mia_list = []
    for mia_name in mias:
        mia_class, mia_kwargs = MIA_REGISTRY[mia_name]
        run_mia_kwargs = mia_kwargs.copy()

        # Append ShadowModelPool if mia needs it
        if issubclass(mia_class, AbstractShadowMIA):
            run_mia_kwargs["shadow_model_pool"] = shadow_model_pool
        if mia_class is ReferenceBasedMIA:
            run_mia_kwargs["reference_model_wrapper"] = reference_model_wrapper

        mia = mia_class(model_wrapper, **run_mia_kwargs)  # type: ignore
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
