# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""CLI to auto-generate PANAME use cases from OpenML or HuggingFace Hub."""

from __future__ import annotations

import logging
from pathlib import Path

import tyro

from paname.use_case_generator.generator import (
    generate_hf_causal_lm_use_case,
    generate_sklearn_openml_use_case,
    register_use_case,
    write_use_case,
)
from paname.use_case_generator.metadata import fetch_huggingface_metadata, fetch_openml_metadata


logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def from_openml(
    data_id: int,
    model: str = "GradientBoostingClassifier",
    n_members: int = 500,
    n_non_members: int = 1500,
    register: bool = True,
) -> None:
    """Generate a use case from an OpenML dataset.

    Parameters
    ----------
    data_id : int
        OpenML dataset ID (e.g. 1590 for Adult, 1596 for Covertype).
    model : str
        Scikit-learn model class name.
    n_members : int
        Number of member samples (training set).
    n_non_members : int
        Number of non-member samples (held-out set).
    register : bool
        Whether to auto-register in run_mia.py.
    """
    logger.info(f"Fetching OpenML dataset {data_id} metadata...")
    metadata = fetch_openml_metadata(data_id, model_name=model)
    logger.info(f"Dataset: {metadata.dataset_name} ({metadata.n_samples} samples, {metadata.n_features} features)")
    logger.info(f"Task: {metadata.task_type} | Target: {metadata.target_column}")

    use_case_code, model_card, constant_name = generate_sklearn_openml_use_case(
        metadata, n_members=n_members, n_non_members=n_non_members
    )

    filename = f"sklearn_openml_{metadata.dataset_name.lower().replace('-', '_').replace(' ', '_')}"
    use_case_path, model_card_path = write_use_case(use_case_code, model_card, constant_name, filename)

    print(f"\nGenerated files:")
    print(f"  Use case:   {use_case_path}")
    print(f"  Model card: {model_card_path}")

    if register:
        variable_name = constant_name
        registered = register_use_case(constant_name, filename, variable_name)
        if registered:
            print(f"  Registered: {constant_name} in scripts/run_mia.py")
        else:
            print(f"  Already registered: {constant_name}")

    print(f"\nRun with:")
    print(f"  python scripts/run_mia.py run-mia {constant_name} --mias Loss")


def from_huggingface(
    model_id: str,
    register: bool = True,
) -> None:
    """Generate a use case from a HuggingFace Hub model.

    Parameters
    ----------
    model_id : str
        HuggingFace model identifier (e.g. "EleutherAI/pythia-70m").
    register : bool
        Whether to auto-register in run_mia.py.

    Note: For causal LM models, the audit dataset factory is left as a TODO
    since membership annotation requires knowledge of the training data.
    """
    logger.info(f"Fetching HuggingFace model {model_id} metadata...")
    metadata = fetch_huggingface_metadata(model_id)
    logger.info(f"Model: {metadata.model_name} | Task: {metadata.task_type} | Library: {metadata.hf_library}")

    if metadata.task_type != "text-generation":
        logger.warning(
            f"Task type '{metadata.task_type}' — only 'text-generation' (causal LM) is fully templated. "
            "The generated file will need manual adjustments."
        )

    use_case_code, model_card, constant_name = generate_hf_causal_lm_use_case(metadata)

    filename = metadata.model_name.lower().replace("-", "_")
    use_case_path, model_card_path = write_use_case(use_case_code, model_card, constant_name, filename)

    print(f"\nGenerated files:")
    print(f"  Use case:   {use_case_path}")
    print(f"  Model card: {model_card_path}")

    if register:
        variable_name = constant_name
        module_name = filename
        registered = register_use_case(constant_name, module_name, variable_name)
        if registered:
            print(f"  Registered: {constant_name} in scripts/run_mia.py")
        else:
            print(f"  Already registered: {constant_name}")

    if metadata.task_type == "text-generation":
        print(f"\n⚠ TODO: Implement _load_audit_dataset() in the generated use case.")
        print(f"  You need to define which samples are members (training data) vs non-members.")

    print(f"\nRun with:")
    print(f"  python scripts/run_mia.py run-mia {constant_name} --mias Loss")


if __name__ == "__main__":
    tyro.extras.subcommand_cli_from_dict(
        {
            "from-openml": from_openml,
            "from-huggingface": from_huggingface,
        }
    )
