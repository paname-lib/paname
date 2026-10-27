# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

import argparse
import logging
from pathlib import Path
from time import perf_counter
from typing import Any, Literal, TypeVar

import tyro

from paname.config import _CACHE_PATH, configure_logging
from paname.extraction_techniques.mia.attack_model import DirectAttackModelMIA
from paname.extraction_techniques.mia.base import AbstractMIA, SignalBasedAbstractMIA
from paname.extraction_techniques.mia.gradient import GradientMIA
from paname.extraction_techniques.mia.loss import LossMIA
from paname.extraction_techniques.mia.min_k_prob import MinKProbMIA
from paname.extraction_techniques.mia.neighborhood import NeighborhoodMIA
from paname.extraction_techniques.mia.noise_label_only import NoiseLabelOnlyMIA
from paname.extraction_techniques.mia.perplexity import PerplexityMIA
from paname.extraction_techniques.mia.reference_based import ReferenceBasedMIA
from paname.extraction_techniques.mia.shadow_models.attacks.attack_model import AttackModelWithShadowModelsMIA
from paname.extraction_techniques.mia.shadow_models.attacks.base import AbstractShadowMIA
from paname.extraction_techniques.mia.shadow_models.attacks.lira import LiRA
from paname.extraction_techniques.mia.shadow_models.attacks.rmia import RMIA
from paname.extraction_techniques.mia.zlib import ZlibMIA
from paname.mia_runner import run_mia_audit
from paname.reporting.lang import LEXICON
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
    from use_cases.ministrallm_fineweb_vllm_offline import MINISTRAL_FINEWEB_SAFETENSORS
except ImportError:
    MINISTRAL_FINEWEB_SAFETENSORS = None

logger = logging.getLogger(__name__)

ModelWrapperT = TypeVar("ModelWrapperT")

## Registry
# Registry of use-cases & MIAs

ReportLanguage = Literal["en", "fr"]

MIAName = Literal[
    # Simple score based attacks
    "Loss",
    # Simple gradient-based attacks
    "Gradient",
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

MiaRegistry = dict[MIAName, tuple[type[AbstractMIA] | type[SignalBasedAbstractMIA], dict[str, Any]]]
MIA_REGISTRY: MiaRegistry = {
    "Loss": (LossMIA, {}),
    "Gradient": (GradientMIA, {}),
    "Perplexity": (PerplexityMIA, {}),
    "Z-lib": (ZlibMIA, {}),
    "Min-k-prob": (MinKProbMIA, {"k": 10}),
    "NoiseLabelOnly": (NoiseLabelOnlyMIA, {}),
    "direct-attack-model": (DirectAttackModelMIA, {"signal_extractor": LogitsExtractor()}),
    "shadow-attack-model": (AttackModelWithShadowModelsMIA, {"signal_extractor": LogitsExtractor()}),
    "LiRA": (LiRA, {}),
    "RMIA": (RMIA, {}),
    "Neighborhood": (NeighborhoodMIA, {}),
    "Reference-based": (ReferenceBasedMIA, {}),
}

STOCHASTIC_MIAS = {
    "NoiseLabelOnly",
    "direct-attack-model",
    "shadow-attack-model",
    "RMIA",
    "Neighborhood",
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
    if v is not None:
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
    report_language: ReportLanguage = "en",
    seed: int | None = None,
) -> None:
    """

    ``seed`` controls stochastic MIAs and shadow model training. If omitted,
    use the use case's seed (or 0). Target-model training and dataset selection
    keep the seeds configured by the use case factories.

    Note: ShadowModelPool should be a singleton
    """

    if mias is None:
        mias = ["Loss"]

    # Load use-case from registered
    if use_case_name not in FILTERED_PANAME_USE_CASE_REGISTRY:
        raise ValueError(f"Use case '{use_case_name}' unavailable; check its optional dependencies.")
    use_case = FILTERED_PANAME_USE_CASE_REGISTRY[use_case_name]
    if seed is None:
        seed = use_case.seed if use_case.seed is not None else 0
    started = perf_counter()
    logger.info("Loading target model for use case %s", use_case_name)
    model_wrapper = use_case.model_wrapper_factory()
    logger.info("Loaded target model for use case %s in %.2f seconds", use_case_name, perf_counter() - started)
    shadow_model_pool = None
    reference_model_wrapper = None
    if use_case.shadow_model_pool_factory is not None and use_case.calibration_dataset_factory is not None:
        logger.info("Loading shadow model pool for use case %s", use_case_name)
        shadow_dataset = use_case.calibration_dataset_factory()
        shadow_model_pool = use_case.shadow_model_pool_factory(shadow_dataset, _CACHE_PATH / use_case_name, seed)
    if "Reference-based" in mias:
        if use_case.reference_model_wrapper_factory is None:
            raise ValueError(
                f"Use case {use_case_name} does not define a reference model, so it cannot run the Reference-based MIA."
            )
        logger.info("Loading reference model for use case %s", use_case_name)
        reference_model_wrapper = use_case.reference_model_wrapper_factory()
    target_model_name = use_case.target_model_name

    # Instanciate all mias
    mia_list = []
    for mia_name in mias:
        mia_class, mia_kwargs = MIA_REGISTRY[mia_name]
        run_mia_kwargs = mia_kwargs.copy()
        if mia_name in STOCHASTIC_MIAS:
            run_mia_kwargs["seed"] = seed

        # Append ShadowModelPool if mia needs it
        if issubclass(mia_class, AbstractShadowMIA):
            run_mia_kwargs["shadow_model_pool"] = shadow_model_pool
        if mia_class is ReferenceBasedMIA:
            run_mia_kwargs["reference_model_wrapper"] = reference_model_wrapper

        mia = mia_class(model_wrapper, **run_mia_kwargs)  # type: ignore
        mia_list.append(mia)

    mia_results_dict = run_mia_audit(use_case=use_case, mia_list=mia_list, output_dir=output_dir)

    report_path = generate_mia_report(
        results=mia_results_dict,
        output_dir=output_dir,
        title=LEXICON[report_language].run_mia_title.format(use_case_name=use_case_name, mias=", ".join(mias)),
        language=report_language,
        target_model_name=target_model_name,
        random_state=seed,
    )

    logger.info(
        "MIA report for use case %s generated at %s in %.2f seconds",
        use_case_name,
        report_path,
        perf_counter() - started,
    )


def dispatch(args: list[str]) -> None:
    """Parse commands after application logging has been configured."""
    for name, use_case in PANAME_USE_CASE_REGISTRY.items():
        if use_case is None:
            logger.debug("Use case '%s' unavailable due to a missing optional dependency", name)
    tyro.extras.subcommand_cli_from_dict(
        {
            "list-use-cases": list_paname_use_cases,
            "list-mias": list_mias,
            "run-mia": run_mia_cli,
        },
        args=args,
        description="Logging options: --log-level {DEBUG,INFO,WARNING,ERROR,CRITICAL}, --log-file PATH.",
    )


def main(args: list[str] | None = None) -> None:
    """Run commands, recording terminal failures once and exiting unsuccessfully."""
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--log-level", choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"], default="INFO")
    parser.add_argument("--log-file", type=Path)
    options, remaining = parser.parse_known_args(args)
    try:
        configure_logging(options.log_level, options.log_file)
    except (ValueError, OSError) as error:
        parser.error(f"Cannot configure logging: {error}")
    try:
        dispatch(remaining)
    except (ValueError, FileNotFoundError, PermissionError) as error:
        logger.error("Command failed: %s", error)
        raise SystemExit(1) from None
    except Exception:  # pylint: disable=broad-exception-caught
        logger.exception("Command failed unexpectedly")
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
