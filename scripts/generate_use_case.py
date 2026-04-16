# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""CLI to auto-generate PANAME use cases from URLs or identifiers.

Usage examples:

    # OpenML dataset + sklearn model (fully automated)
    python scripts/generate_use_case.py add --model GradientBoostingClassifier --dataset https://www.openml.org/d/1590

    # HuggingFace model + dataset (naive split)
    python scripts/generate_use_case.py add --model EleutherAI/pythia-70m --dataset https://huggingface.co/datasets/monology/pile-uncopyrighted

    # MIMIR-compatible: proper length filtering + deduplication for LLM MIA
    python scripts/generate_use_case.py add-mimir --model EleutherAI/pythia-70m \\
        --member-dataset monology/pile-uncopyrighted \\
        --non-member-dataset Salesforce/wikitext --non-member-split validation

    # With paper and github links (added to model card)
    python scripts/generate_use_case.py add --model EleutherAI/pythia-70m --paper https://arxiv.org/abs/2304.01373

    # Shorthand notation
    python scripts/generate_use_case.py add --model GradientBoostingClassifier --dataset openml:1590
"""

from __future__ import annotations

import logging
import sys

import tyro

from paname.use_case_generator.generator import (
    MimirUseCaseConfig,
    generate_hf_causal_lm_use_case,
    generate_hf_causal_lm_with_dataset_use_case,
    generate_hf_mimir_use_case,
    generate_sklearn_openml_use_case,
    register_use_case,
    write_use_case,
)
from paname.use_case_generator.metadata import (
    ModelMetadata,
    fetch_hf_dataset_metadata,
    fetch_huggingface_metadata,
    fetch_openml_metadata,
)
from paname.use_case_generator.url_parser import ParsedSource, SourceType, parse_source


logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def _resolve_inputs(
    model_src: ParsedSource,
    dataset_src: ParsedSource | None,
    paper_src: ParsedSource | None,
    github_src: ParsedSource | None,
) -> ModelMetadata:
    """Build a unified ModelMetadata from parsed sources."""

    # --- sklearn + OpenML path ---
    if model_src.source_type == SourceType.SKLEARN_MODEL:
        if dataset_src is None:
            logger.error("sklearn models require --dataset (e.g. https://www.openml.org/d/1590 or openml:1590)")
            sys.exit(1)
        if dataset_src.source_type != SourceType.OPENML_DATASET:
            logger.error(f"sklearn models only support OpenML datasets, got: {dataset_src.source_type.value}")
            sys.exit(1)

        metadata = fetch_openml_metadata(int(dataset_src.identifier), model_name=model_src.identifier)
        if paper_src and paper_src.source_type == SourceType.ARXIV_PAPER:
            metadata.paper_url = f"https://arxiv.org/abs/{paper_src.identifier}"
        if github_src and github_src.source_type == SourceType.GITHUB_REPO:
            metadata.github_url = github_src.raw_input
        return metadata

    # --- HuggingFace model path ---
    if model_src.source_type == SourceType.HF_MODEL:
        metadata = fetch_huggingface_metadata(model_src.identifier)

        # Enrich with explicit dataset
        if dataset_src and dataset_src.source_type == SourceType.HF_DATASET:
            metadata.hf_dataset_id = dataset_src.identifier
            ds_meta = fetch_hf_dataset_metadata(dataset_src.identifier)
            metadata.hf_dataset_text_column = ds_meta["text_column"]
            metadata.hf_dataset_split_train = ds_meta["split_train"]
            metadata.hf_dataset_split_test = ds_meta["split_test"]
        elif dataset_src and dataset_src.source_type == SourceType.OPENML_DATASET:
            logger.error("Cannot combine a HuggingFace model with an OpenML dataset (different frameworks)")
            sys.exit(1)
        elif metadata.hf_datasets:
            # Auto-infer dataset from model card
            inferred = metadata.hf_datasets[0]
            logger.info(f"No --dataset given, inferred from model card: {inferred}")
            metadata.hf_dataset_id = inferred
            try:
                ds_meta = fetch_hf_dataset_metadata(inferred)
                metadata.hf_dataset_text_column = ds_meta["text_column"]
                metadata.hf_dataset_split_train = ds_meta["split_train"]
                metadata.hf_dataset_split_test = ds_meta["split_test"]
            except Exception:
                logger.warning(f"Could not fetch dataset metadata for {inferred}, using defaults")

        # Enrich with paper
        if paper_src and paper_src.source_type == SourceType.ARXIV_PAPER:
            if paper_src.identifier not in metadata.hf_arxiv_ids:
                metadata.hf_arxiv_ids.append(paper_src.identifier)
            metadata.paper_url = f"https://arxiv.org/abs/{paper_src.identifier}"

        # Enrich with github
        if github_src and github_src.source_type == SourceType.GITHUB_REPO:
            metadata.github_url = github_src.raw_input

        return metadata

    logger.error(f"Cannot determine model type from: {model_src.raw_input}")
    logger.error("Expected: sklearn model name (e.g. GradientBoostingClassifier) or HF model (e.g. EleutherAI/pythia-70m)")
    sys.exit(1)


def _print_result(use_case_path, model_card_path, constant_name, register):
    print(f"\nGenerated files:")
    print(f"  Use case:   {use_case_path}")
    print(f"  Model card: {model_card_path}")

    if register:
        filename = use_case_path.stem
        registered = register_use_case(constant_name, filename, constant_name)
        if registered:
            print(f"  Registered: {constant_name} in scripts/run_mia.py")
        else:
            print(f"  Already registered: {constant_name}")

    print(f"\nRun with:")
    print(f"  python scripts/run_mia.py run-mia {constant_name} --mias Loss")


def add(
    model: str,
    dataset: str = "",
    paper: str = "",
    github: str = "",
    n_members: int = 500,
    n_non_members: int = 1500,
    register: bool = True,
) -> None:
    """Generate a PANAME use case from model/dataset/paper URLs or identifiers.

    Parameters
    ----------
    model : str
        Model URL or identifier. Examples:
        - sklearn: ``GradientBoostingClassifier``, ``RandomForestClassifier``
        - HuggingFace: ``EleutherAI/pythia-70m``, ``https://huggingface.co/openai-community/gpt2``
    dataset : str
        Dataset URL or identifier (optional for HF models). Examples:
        - OpenML: ``https://www.openml.org/d/1590``, ``openml:1590``
        - HuggingFace: ``https://huggingface.co/datasets/EleutherAI/pile``
    paper : str
        Paper URL (optional, added to model card). Example: ``https://arxiv.org/abs/2304.01373``
    github : str
        GitHub repo URL (optional, added to model card). Example: ``https://github.com/EleutherAI/pythia``
    n_members : int
        Number of member samples.
    n_non_members : int
        Number of non-member samples.
    register : bool
        Whether to auto-register in run_mia.py.
    """
    # Parse all inputs
    model_src = parse_source(model)
    dataset_src = parse_source(dataset) if dataset else None
    paper_src = parse_source(paper) if paper else None
    github_src = parse_source(github) if github else None

    logger.info(f"Model:   {model_src.source_type.value} -> {model_src.identifier}")
    if dataset_src:
        logger.info(f"Dataset: {dataset_src.source_type.value} -> {dataset_src.identifier}")
    if paper_src:
        logger.info(f"Paper:   {paper_src.source_type.value} -> {paper_src.identifier}")
    if github_src:
        logger.info(f"GitHub:  {github_src.source_type.value} -> {github_src.identifier}")

    # Resolve to unified metadata
    metadata = _resolve_inputs(model_src, dataset_src, paper_src, github_src)

    # Route to the right generator
    if metadata.framework == "sklearn" and metadata.openml_data_id is not None:
        use_case_code, model_card, constant_name = generate_sklearn_openml_use_case(
            metadata, n_members=n_members, n_non_members=n_non_members
        )
        filename = f"sklearn_openml_{metadata.dataset_name.lower().replace('-', '_').replace(' ', '_')}"

    elif metadata.task_type == "text-generation" and metadata.hf_dataset_id:
        use_case_code, model_card, constant_name = generate_hf_causal_lm_with_dataset_use_case(
            metadata,
            n_members=min(n_members, 50),  # sensible default for LLMs
            n_non_members=min(n_non_members, 50),
        )
        filename = metadata.model_name.lower().replace("-", "_")

    elif metadata.source == "huggingface":
        use_case_code, model_card, constant_name = generate_hf_causal_lm_use_case(metadata)
        filename = metadata.model_name.lower().replace("-", "_")

    else:
        logger.error(f"No generator available for framework={metadata.framework}, task={metadata.task_type}")
        sys.exit(1)

    # Write files
    use_case_path, model_card_path = write_use_case(use_case_code, model_card, constant_name, filename)
    _print_result(use_case_path, model_card_path, constant_name, register)

    # Warnings
    if metadata.source == "huggingface" and not metadata.hf_dataset_id:
        print(f"\n[!] TODO: Implement _load_audit_dataset() in {use_case_path}")
        print(f"    You need to define which samples are members (training data) vs non-members.")


def add_mimir(
    model: str,
    member_dataset: str,
    non_member_dataset: str = "",
    member_split: str = "train",
    non_member_split: str = "validation",
    text_column: str = "text",
    pile_subset: str = "",
    n_samples: int = 100,
    min_len: int = 100,
    max_len: int = 200,
    paper: str = "",
    github: str = "",
    register: bool = True,
) -> None:
    """Generate a PANAME use case with MIMIR-compatible data preparation.

    Uses length filtering, truncation, BERT mask-model check, and deduplication
    as described in Duan et al. (2024) "Do Membership Inference Attacks Work on
    Large Language Models?" (https://arxiv.org/abs/2402.07841).

    Parameters
    ----------
    model : str
        HuggingFace model identifier or URL. Example: ``EleutherAI/pythia-70m``
    member_dataset : str
        HuggingFace dataset for members (training data).
        Example: ``monology/pile-uncopyrighted``
    non_member_dataset : str
        HuggingFace dataset for non-members. If empty, uses same dataset as
        members with a different split.
        Example: ``Salesforce/wikitext``
    member_split : str
        Split to use for members (default: train).
    non_member_split : str
        Split to use for non-members (default: validation).
    text_column : str
        Name of the text column in the dataset (default: text).
    pile_subset : str
        If set, only use texts from this Pile subset.
        Example: ``wikipedia_(en)``, ``github``, ``arxiv``
    n_samples : int
        Number of samples per split after filtering (default: 100).
    min_len : int
        Minimum text length in whitespace tokens (default: 100).
    max_len : int
        Maximum text length in whitespace tokens; texts are truncated (default: 200).
    paper : str
        Paper URL (optional). Example: ``https://arxiv.org/abs/2304.01373``
    github : str
        GitHub URL (optional). Example: ``https://github.com/EleutherAI/pythia``
    register : bool
        Whether to auto-register in run_mia.py.
    """
    model_src = parse_source(model)
    if model_src.source_type != SourceType.HF_MODEL:
        logger.error(f"add-mimir requires a HuggingFace model, got: {model_src.source_type.value}")
        sys.exit(1)

    logger.info(f"Model:            {model_src.identifier}")
    logger.info(f"Member dataset:   {member_dataset} (split={member_split})")
    logger.info(f"Non-member:       {non_member_dataset or member_dataset} (split={non_member_split})")
    logger.info(f"MIMIR filtering:  min_len={min_len}, max_len={max_len}, n_samples={n_samples}")
    if pile_subset:
        logger.info(f"Pile subset:      {pile_subset}")

    metadata = fetch_huggingface_metadata(model_src.identifier)

    # Enrich with optional links
    paper_src = parse_source(paper) if paper else None
    github_src = parse_source(github) if github else None
    if paper_src and paper_src.source_type == SourceType.ARXIV_PAPER:
        if paper_src.identifier not in metadata.hf_arxiv_ids:
            metadata.hf_arxiv_ids.append(paper_src.identifier)
        metadata.paper_url = f"https://arxiv.org/abs/{paper_src.identifier}"
    if github_src and github_src.source_type == SourceType.GITHUB_REPO:
        metadata.github_url = github_src.raw_input

    mimir_config = MimirUseCaseConfig(
        member_dataset_id=member_dataset,
        member_split=member_split,
        non_member_dataset_id=non_member_dataset,
        non_member_split=non_member_split,
        text_column=text_column,
        pile_subset=pile_subset or None,
        n_samples=n_samples,
        min_len=min_len,
        max_len=max_len,
    )

    use_case_code, model_card, constant_name = generate_hf_mimir_use_case(metadata, mimir_config)

    filename = metadata.model_name.lower().replace("-", "_")
    if pile_subset:
        filename += f"_{pile_subset.lower().replace(' ', '_')}"

    use_case_path, model_card_path = write_use_case(use_case_code, model_card, constant_name, filename)
    _print_result(use_case_path, model_card_path, constant_name, register)


if __name__ == "__main__":
    tyro.extras.subcommand_cli_from_dict(
        {
            "add": add,
            "add-mimir": add_mimir,
        }
    )
