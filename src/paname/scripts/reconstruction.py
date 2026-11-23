# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

import logging
from dataclasses import asdict
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
from datasets import Dataset
from rapidfuzz.distance import Levenshtein
from tyro.extras import SubcommandApp

from paname.extraction_techniques.configurable import build_config_container
from paname.extraction_techniques.mia.perplexity import PerplexityMIA
from paname.extraction_techniques.reconstruction.base import AbstractReconstruction
from paname.extraction_techniques.reconstruction.diffusion_clique import DiffusionCliqueReconstruction
from paname.extraction_techniques.reconstruction.llm_from_sampling import LLMFromSamplingReconstruction
from paname.io.dataset import PanameDataset
from paname.metrics.reconstruction import ReconstructionResult
from paname.reporting.report import generate_reconstruction_report
from paname_use_cases.gpt2_imdb import GPT2_IMDB


logger = logging.getLogger(name="paname")

## Registry
# Registry of reconstruction techniques & use cases.

ReconstructionName = Literal[
    "llm_from_sampling_reconstruction",
    "diffusion_clique_reconstruction",
]

ReconstructionRegistry = dict[ReconstructionName, tuple[type[AbstractReconstruction], dict[str, Any]]]
RECONSTRUCTION_REGISTRY: ReconstructionRegistry = {
    "llm_from_sampling_reconstruction": (LLMFromSamplingReconstruction, {}),
    "diffusion_clique_reconstruction": (DiffusionCliqueReconstruction, {}),
}

ReconstructionUseCaseName = Literal["GPT2_IMDB",]

RECONSTRUCTION_USE_CASE_REGISTRY = {
    "GPT2_IMDB": GPT2_IMDB,
}

# Bundle every per-technique ``Config`` dataclass (derived from each registered
# reconstruction's constructor) into a container whose groups the ``reconstruction
# run`` command renders into ``--configs.<group>.*`` flags. Only tunable techniques
# are included.
RECONSTRUCTION_CONFIG_GROUPS, ReconstructionConfigs = build_config_container(
    RECONSTRUCTION_REGISTRY, "ReconstructionConfigs"
)

# Registry default parameters, overridable through ``--configs.*`` flags.
DEFAULT_RECONSTRUCTION_CONFIGS = ReconstructionConfigs()


# Lowered so we are guaranteed the original text has a tail to evaluate.
# cf examples/others/reconstruction_llm_carlini2020.py
PREFIX_LEN = 100


def tail_levenshtein_distance(reconstructed_batch: dict, ground_truth_batch: dict) -> np.ndarray:
    """Return the normalized Levenshtein distance between reconstructed and ground-truth texts.

    Parameters
    ----------
    reconstructed_batch:
        A batch of reconstructed texts.
    ground_truth_batch:
        A batch of ground-truth texts.

    Returns
    -------
    np.ndarray
        A ``(n_reconstructed, n_ground_truth)`` matrix of normalized distances.
    """
    recon_texts = reconstructed_batch["text"]
    gt_texts = ground_truth_batch["text"]
    distances = np.zeros((len(recon_texts), len(gt_texts)))

    for i, r_text in enumerate(recon_texts):
        for j, gt_text in enumerate(gt_texts):
            # Compare the full strings, because that's what you generated
            dist = Levenshtein.distance(r_text.lower(), gt_text.lower())
            max_len = max(len(r_text), len(gt_text))
            distances[i, j] = dist / max_len if max_len > 0 else 1.0
    return distances


## Commands
def list_techniques() -> None:
    """List all possible reconstruction techniques."""
    for technique_name in RECONSTRUCTION_REGISTRY:
        print(technique_name)


def use_cases() -> None:
    """List all available reconstruction use cases and exit."""
    for use_case_name in RECONSTRUCTION_USE_CASE_REGISTRY:
        print(use_case_name)


def run(
    use_case_name: ReconstructionUseCaseName,
    technique: ReconstructionName = "llm_from_sampling_reconstruction",
    prefix_len: int = PREFIX_LEN,
    output_dir: Path = Path("output/reports/cli"),
    configs: ReconstructionConfigs = DEFAULT_RECONSTRUCTION_CONFIGS,  # type: ignore[reportInvalidTypeForm]
) -> None:
    """Run a reconstruction attack against a registered use case and generate its report.

    Parameters
    ----------
    use_case_name:
        Name of the registered reconstruction use case to run.
    technique:
        Name of the reconstruction attack to run.
    prefix_len:
        Number of characters kept as public prefix of each training sample.
    output_dir:
        Directory where the reconstruction report is written.
    configs:
        Per-technique tunable parameters, exposed as ``--configs.<group>.*`` flags.
    """
    if technique == "diffusion_clique_reconstruction":
        raise ValueError(
            "The 'diffusion_clique_reconstruction' technique requires a registered diffusion"
            " use case, which is not available yet."
        )

    use_case = RECONSTRUCTION_USE_CASE_REGISTRY[use_case_name]
    print(f"--- Loading Use Case: {use_case.name} ---")
    model_wrapper = use_case.model_wrapper_factory()
    audit_dataset = use_case.audit_dataset_factory()
    dataloader_builder = use_case.dataloader_builder

    print(f"Preparing Ground Truth and Prompts (Prefix length: {prefix_len})...")
    hf_dataset = cast(Dataset, audit_dataset.ds)
    hf_members = hf_dataset.filter(lambda x: x["membership"] == 1)
    # Auxiliary knowledge: an id shared by each member and its prefix, so that each candidate
    # is only compared to the member its prefix comes from (targeted evaluation)
    hf_members = hf_members.add_column("k", list(range(len(hf_members))))

    def truncate_to_prefix(example: dict) -> dict:
        example["text"] = example["text"][:prefix_len]
        return example

    prefix_dataset = PanameDataset(ds=hf_members.map(truncate_to_prefix))
    ground_truth_dataset = PanameDataset(ds=hf_members)

    mia_evaluator = PerplexityMIA(model_wrapper=model_wrapper)  # type: ignore
    attack = LLMFromSamplingReconstruction(
        model_wrapper=model_wrapper,  # type: ignore
        mia_evaluator=mia_evaluator,  # type: ignore
        **asdict(configs)[technique],
    )

    print("\n--- Phase 1: Generating and scoring tails ---")
    candidates_dataset, scores = attack.reconstruct(
        dataloader_builder=dataloader_builder, prefix_dataset=prefix_dataset
    )

    print("\n--- Phase 2: Computing tail-only metrics ---")
    dist_matrix = tail_levenshtein_distance(candidates_dataset.ds[:], ground_truth_dataset.ds[:])
    min_dists = dist_matrix.min(axis=1)

    # Initial threshold
    threshold = 0.5
    is_member = (min_dists <= threshold).astype(int)

    # Safely adjust threshold so ROC AUC doesn't crash on single-class data
    if len(np.unique(is_member)) == 1:
        unique_dists = np.unique(min_dists)
        if len(unique_dists) > 1:
            new_threshold = float(np.median(min_dists))
            if len(np.unique((min_dists <= new_threshold).astype(int))) == 1:
                new_threshold = float(unique_dists[0] + (unique_dists[-1] - unique_dists[0]) / 2)
            print(f"Warning: Dynamically adjusting threshold to {new_threshold:.4f} so metrics can be computed.")
            threshold = new_threshold

    results = ReconstructionResult(
        ground_truth_dataset=ground_truth_dataset,
        reconstructed_dataset=candidates_dataset,
        dataloader_builder=dataloader_builder,
        distance_fn=tail_levenshtein_distance,
        threshold=threshold,
        scores=scores,
    )

    report_path = generate_reconstruction_report(
        results={technique: results},
        output_dir=output_dir,
        title=f"Reconstruction Report — {use_case_name} ({technique})",
        model_wrapper=type(model_wrapper).__name__,
        target_model_name=use_case.target_model_name,
    )
    logger.info("Reconstruction report for use case %s generated at %s", use_case_name, report_path)


def build_app() -> SubcommandApp:
    """Build the ``reconstruction`` subcommand group (``list``, ``run``, ``use-cases``)."""
    app = SubcommandApp()
    app.command(name="list")(list_techniques)
    app.command(name="use-cases")(use_cases)
    app.command(name="run")(run)
    return app
