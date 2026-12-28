# SPDX-FileCopyrightText: 2026 PANAME Consortium (ANSSI, CNIL, Inria and PEReN)
#
# SPDX-License-Identifier: MIT

"""Command-line interface for running membership inference attacks (``paname mia``).

This module defines the ``mia`` subcommands (``list``, ``run``, ``use-cases``)
and the registries mapping attack names and use-case names to their classes and
default constructor configurations.
"""

import logging
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
from typing import Any, Literal

from tyro.extras import SubcommandApp

from paname.config import _CACHE_PATH
from paname.extraction_techniques.configurable import build_config_container
from paname.extraction_techniques.mia.attack_model import AttackModelWithShadowModelsMIA, DirectAttackModelMIA
from paname.extraction_techniques.mia.base import AbstractMIA, AbstractShadowMIA, SignalBasedAbstractMIA
from paname.extraction_techniques.mia.gradient import GradientMIA
from paname.extraction_techniques.mia.lira import LiRA
from paname.extraction_techniques.mia.loss import LossMIA
from paname.extraction_techniques.mia.min_k_prob import MinKProbMIA
from paname.extraction_techniques.mia.neighborhood import NeighborhoodMIA
from paname.extraction_techniques.mia.noise_label_only import NoiseLabelOnlyMIA
from paname.extraction_techniques.mia.perplexity import PerplexityMIA
from paname.extraction_techniques.mia.reference_based import ReferenceBasedMIA
from paname.extraction_techniques.mia.rmia import RMIA
from paname.extraction_techniques.mia.zlib import ZlibMIA
from paname.mia_runner import run_mia_audit
from paname.reporting.lang import LEXICON
from paname.reporting.report import generate_mia_report
from paname.signal_extraction.extractors import LogitsExtractor, MaskedLMEnergyExtractor
from paname_use_cases.apertus70b_canaries import APERTUS70B_CANARIES
from paname_use_cases.cifar10_mobilenet import ONNX_IMAGE_CLASSIFIER_CIFAR10, TORCH_IMAGE_CLASSIFIER_CIFAR10
from paname_use_cases.gpt2_imdb import GPT2_IMDB
from paname_use_cases.gpt2_wikitext import GPT2_WIKITEXT
from paname_use_cases.ministrallm_fineweb_hf_lm import MINISTRAL_FINEWEB_HF
from paname_use_cases.pythia_mimir import PYTHIA_MIMIR_PILE_13_0_8
from paname_use_cases.random_forest_1m import RANDOM_FOREST_1M
from paname_use_cases.resnet18_cifar10_shadow import RESNET18_CIFAR10_SHADOW
from paname_use_cases.sklearn_classifier_synthetic import SKLEARN_CLASSIFIER_SYNTHETIC
from paname_use_cases.sklearn_regressor_synthetic import SKLEARN_REGRESSOR_SYNTHETIC


try:
    from paname_use_cases.ministrallm_fineweb_gguf import MINISTRAL_FINEWEB_GGUF
except ImportError:
    MINISTRAL_FINEWEB_GGUF = None
try:
    from paname_use_cases.ministrallm_fineweb_vllm_offline import MINISTRAL_FINEWEB_SAFETENSORS
except ImportError:
    MINISTRAL_FINEWEB_SAFETENSORS = None

logger = logging.getLogger(name="paname")

## Registry
# Registry of use-cases & MIAs
# TODO define registry automatically from files ?

ReportLanguage = Literal["en", "fr"]

MIAName = Literal[
    # Simple score based extraction techniques
    "Loss",
    # Simple gradient-based extraction techniques
    "Gradient",
    # Simple score based extraction techniques (LLM only)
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
    # Reference-based (MLM only)
    "MLM-likelihood-ratio",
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
    "MLM-likelihood-ratio": (ReferenceBasedMIA, {"signal_extractor": MaskedLMEnergyExtractor()}),
}

STOCHASTIC_MIAS = {
    "NoiseLabelOnly",
    "direct-attack-model",
    "shadow-attack-model",
    "RMIA",
    "Neighborhood",
}

# Bundle the ``Config`` dataclass of every extraction technique dataclass (derived from each registered MIA's
# constructor) into a container whose groups the ``mia run`` command renders into
# ``--configs.<group>.*`` flags. Only tunable MIAs are included.
MIA_CONFIG_GROUPS, MIAConfigs = build_config_container(MIA_REGISTRY, "MIAConfigs")

# Registry default parameters, overridable through ``--configs.*`` flags.
DEFAULT_MIA_CONFIGS = MIAConfigs()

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
    "APERTUS70B_CANARIES",
    "RANDOM_FOREST_1M",
    "RESNET18_CIFAR10_SHADOW",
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
    "APERTUS70B_CANARIES": APERTUS70B_CANARIES,
    "RANDOM_FOREST_1M": RANDOM_FOREST_1M,
    "RESNET18_CIFAR10_SHADOW": RESNET18_CIFAR10_SHADOW,
}

FILTERED_PANAME_USE_CASE_REGISTRY = {}

for k, v in PANAME_USE_CASE_REGISTRY.items():
    if v is None:
        logger.warning("Use case '%s' not available due to missing dependency, check install section if needed", k)
    else:
        FILTERED_PANAME_USE_CASE_REGISTRY[k] = v


## Commands
def list_techniques() -> None:
    """List all possible MIAs.
    Note that MIAs are not necessary compatible with the use-case."""
    for mia_name in MIA_REGISTRY:
        print(mia_name)


def use_cases() -> None:
    """List all available MIA use cases and exit."""
    for use_case_name in FILTERED_PANAME_USE_CASE_REGISTRY:
        print(use_case_name)


def run(
    use_case_name: PanameUseCaseName,
    mias: list[MIAName] | None = None,
    output_dir: Path = Path("output/reports/cli"),
    configs: MIAConfigs = DEFAULT_MIA_CONFIGS,  # type: ignore[reportInvalidTypeForm]
    report_language: ReportLanguage = "en",
    seed: int | None = None,
    tpr_fprs: list[float] | None = None,
) -> None:
    """

    ``seed`` controls stochastic MIAs and shadow model training. If omitted,
    use the use case's seed (or 0). Target-model training and dataset selection
    keep the seeds configured by the use case factories.

    Note: ShadowModelPool should be a singleton
    """

    if mias is None:
        mias = ["Loss"]

    # Tunable parameters of each extraction technique, keyed by the matching config group name.
    config_groups = asdict(configs)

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
    requires_reference_model = any(issubclass(MIA_REGISTRY[mia_name][0], ReferenceBasedMIA) for mia_name in mias)
    if requires_reference_model:
        if use_case.reference_model_wrapper_factory is None:
            raise ValueError(
                f"Use case {use_case_name} does not define a reference model, "
                f"so it cannot run the Reference-based MIAs."
            )
        logger.info("Loading reference model for use case %s", use_case_name)
        reference_model_wrapper = use_case.reference_model_wrapper_factory()
    target_model_name = use_case.target_model_name

    # Instanciate all mias
    mia_list = []
    for mia_name in mias:
        mia_class, mia_kwargs = MIA_REGISTRY[mia_name]
        run_mia_kwargs = mia_kwargs.copy()
        # Override the registry defaults with the CLI-tunable parameters,
        # when the selected MIA exposes a parameter group.
        config_group = MIA_CONFIG_GROUPS.get(mia_name)
        if config_group is not None:
            run_mia_kwargs.update(config_groups[config_group])

        if (
            mia_name in STOCHASTIC_MIAS
            and run_mia_kwargs.get("seed") is None
            and run_mia_kwargs.get("random_state") is None
        ):
            run_mia_kwargs["seed"] = seed

        # Append ShadowModelPool if mia needs it
        if issubclass(mia_class, AbstractShadowMIA):
            run_mia_kwargs["shadow_model_pool"] = shadow_model_pool
        if issubclass(mia_class, ReferenceBasedMIA):
            run_mia_kwargs["reference_model_wrapper"] = reference_model_wrapper

        mia = mia_class(model_wrapper, **run_mia_kwargs)  # type: ignore
        mia_list.append(mia)

    mia_results_dict = run_mia_audit(use_case=use_case, mia_list=mia_list, output_dir=output_dir, tpr_fprs=tpr_fprs)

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


def build_app() -> SubcommandApp:
    """Build the ``mia`` subcommand group (``list``, ``run``, ``use-cases``)."""
    app = SubcommandApp()
    app.command(name="list")(list_techniques)
    app.command(name="use-cases")(use_cases)
    app.command(name="run")(run)
    return app
