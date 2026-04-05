# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

from pathlib import Path
from typing import Any, Literal

import tyro

from paname.config import _CACHE_PATH
from paname.extraction_techniques.mia.abstract_shadow_mia import AbstractShadowMIA
from paname.extraction_techniques.mia.base import AbstractMIA, BatchT
from paname.extraction_techniques.mia.lira import LiRA
from paname.extraction_techniques.mia.loss import LossMIA
from paname.extraction_techniques.mia.min_k_prob import MinKProbMIA
from paname.extraction_techniques.mia.perplexity import PerplexityMIA
from paname.extraction_techniques.mia.rmia import RMIA
from paname.extraction_techniques.mia.shokri2017 import ShadowAttackModelMIA
from paname.extraction_techniques.mia.zlib import ZlibMIA
from paname.mia_runner import run_mia_audit
from paname.reporting.report import generate_mia_report
from paname.use_cases.bert_imdb import BERT_IMDB
from paname.use_cases.cifar10_mobilenet import ONNX_IMAGE_CLASSIFIER_CIFAR10, TORCH_IMAGE_CLASSIFIER_CIFAR10
from paname.use_cases.gpt2_imdb import GPT2_IMDB
from paname.use_cases.gpt2_wikitext import GPT2_WIKITEXT
from paname.use_cases.sklearn_classifier_synthetic import (
    SKLEARN_CLASSIFIER_SYNTHETIC,
    SKLEARN_CLASSIFIER_SYNTHETIC_TRANSDUCTIVE,
)
from paname.use_cases.sklearn_regressor_synthetic import (
    SKLEARN_REGRESSOR_SYNTHETIC,
    SKLEARN_REGRESSOR_SYNTHETIC_TRANSDUCTIVE,
)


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
    # Attack Model (w Shadow Models)
    "shadow-attack-model",
    # Likelihood test (w Shadow Models)
    "LiRA",
    "RMIA",
]

MiaRegistry = dict[MIAName, tuple[type[AbstractMIA[BatchT]], dict[str, Any]]]
MIA_REGISTRY: MiaRegistry = {
    "Loss": (LossMIA, {}),
    "Perplexity": (PerplexityMIA, {}),
    "Z-lib": (ZlibMIA, {}),
    "Min-k-prob": (MinKProbMIA, {"k": 10}),
    "shadow-attack-model": (ShadowAttackModelMIA, {}),
    "LiRA": (LiRA, {}),
    "RMIA": (RMIA, {}),
}

PanameUseCaseName = Literal[
    "BERT_IMDB",
    "GPT2_WIKITEXT",
    "GPT2_IMDB",
    "SKLEARN_CLASSIFIER_SYNTHETIC",
    "SKLEARN_CLASSIFIER_SYNTHETIC_TRANSDUCTIVE",
    "SKLEARN_REGRESSOR_SYNTHETIC",
    "SKLEARN_REGRESSOR_SYNTHETIC_TRANSDUCTIVE",
    "TORCH_IMAGE_CLASSIFIER_CIFAR10",
    "ONNX_IMAGE_CLASSIFIER_CIFAR10",
]
PANAME_USE_CASE_REGISTRY = {
    "BERT_IMDB": BERT_IMDB,
    "GPT2_WIKITEXT": GPT2_WIKITEXT,
    "GPT2_IMDB": GPT2_IMDB,
    "SKLEARN_CLASSIFIER_SYNTHETIC": SKLEARN_CLASSIFIER_SYNTHETIC,
    "SKLEARN_CLASSIFIER_SYNTHETIC_TRANSDUCTIVE": SKLEARN_CLASSIFIER_SYNTHETIC_TRANSDUCTIVE,
    "SKLEARN_REGRESSOR_SYNTHETIC": SKLEARN_REGRESSOR_SYNTHETIC,
    "SKLEARN_REGRESSOR_SYNTHETIC_TRANSDUCTIVE": SKLEARN_REGRESSOR_SYNTHETIC_TRANSDUCTIVE,
    "TORCH_IMAGE_CLASSIFIER_CIFAR10": TORCH_IMAGE_CLASSIFIER_CIFAR10,
    "ONNX_IMAGE_CLASSIFIER_CIFAR10": ONNX_IMAGE_CLASSIFIER_CIFAR10,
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
    shadow_model_pool = (
        use_case.shadow_model_pool_factory(_CACHE_PATH) if use_case.shadow_model_pool_factory is not None else None
    )
    target_model_name = use_case.target_model_name

    # Instanciate all mias
    mia_list = []
    for mia_name in mias:
        mia_class, mia_kwargs = MIA_REGISTRY[mia_name]
        run_mia_kwargs = mia_kwargs.copy()

        # Append ShadowModelPool if mia needs it
        if issubclass(mia_class, AbstractShadowMIA):
            run_mia_kwargs["shadow_model_pool"] = shadow_model_pool

        mia = mia_class(model_wrapper, **run_mia_kwargs)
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
