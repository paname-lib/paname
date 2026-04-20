# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Fetch model / dataset metadata from OpenML and HuggingFace Hub."""

from __future__ import annotations

import re
from dataclasses import dataclass, field


@dataclass
class ModelMetadata:
    """Collected metadata about a model + dataset pair."""

    # Identifiers
    source: str  # "openml" or "huggingface"
    model_name: str
    dataset_name: str

    # Model info
    framework: str  # "sklearn", "transformers", "onnx"
    task_type: str  # "classification", "regression", "text-generation", "image-segmentation"

    # Dataset info
    description: str = ""
    n_features: int | None = None
    n_samples: int | None = None
    target_column: str = ""

    # Links
    dataset_url: str = ""
    paper_citation: str = ""
    paper_url: str = ""
    github_url: str = ""
    license: str = ""

    # HuggingFace-specific
    hf_model_id: str = ""
    hf_pipeline_tag: str = ""
    hf_library: str = ""
    hf_tags: list[str] = field(default_factory=list)
    hf_arxiv_ids: list[str] = field(default_factory=list)
    hf_datasets: list[str] = field(default_factory=list)
    hf_dataset_id: str = ""
    hf_dataset_split_train: str = "train"
    hf_dataset_split_test: str = "test"
    hf_dataset_text_column: str = "text"

    # OpenML-specific
    openml_data_id: int | None = None


def fetch_openml_metadata(data_id: int, model_name: str = "GradientBoostingClassifier") -> ModelMetadata:
    """Fetch dataset metadata from OpenML via sklearn."""
    from sklearn.datasets import fetch_openml

    data = fetch_openml(data_id=data_id, as_frame=True, parser="auto")
    df = data.frame

    target_col = data.target_names[0] if data.target_names else ""
    n_features = df.shape[1] - 1 if df is not None else None
    n_samples = df.shape[0] if df is not None else None

    # Extract citation from description
    desc = data.DESCR or ""
    citation = ""
    cite_match = re.search(r"\*\*Please cite\*\*:?\s*(.+?)(?:\n\n|\Z)", desc, re.DOTALL)
    if cite_match:
        citation = cite_match.group(1).strip()

    # Infer task type from target
    task_type = "classification"  # default for OpenML tabular
    if df is not None and target_col:
        target = df[target_col]
        if hasattr(target, "dtype") and target.dtype.kind == "f":
            unique_ratio = target.nunique() / len(target)
            if unique_ratio > 0.1:
                task_type = "regression"

    # Clean up dataset name from OpenML
    dataset_name_clean = (data.details.get("name", f"openml-{data_id}") if hasattr(data, "details") else f"openml-{data_id}")  # type: ignore[union-attr]

    return ModelMetadata(
        source="openml",
        model_name=model_name,
        dataset_name=dataset_name_clean,
        framework="sklearn",
        task_type=task_type,
        description=desc[:500],
        n_features=n_features,
        n_samples=n_samples,
        target_column=target_col,
        dataset_url=data.url or f"https://www.openml.org/d/{data_id}",
        paper_citation=citation,
        openml_data_id=data_id,
    )


def fetch_huggingface_metadata(model_id: str) -> ModelMetadata:
    """Fetch model metadata from HuggingFace Hub."""
    from huggingface_hub import model_info

    info = model_info(model_id)

    tags = info.tags or []
    arxiv_ids = [t.split(":")[-1] for t in tags if t.startswith("arxiv:")]
    datasets = []
    if info.card_data and hasattr(info.card_data, "datasets") and info.card_data.datasets:
        datasets = info.card_data.datasets

    # Infer task type
    pipeline_tag = info.pipeline_tag or ""
    task_type = _hf_pipeline_to_task(pipeline_tag, tags)

    # Infer framework
    library = info.library_name or ""
    framework = "transformers"  # default
    if library in ("sklearn", "scikit-learn"):
        framework = "sklearn"
    elif "onnx" in library.lower() or "onnx" in tags:
        framework = "onnx"

    license_str = ""
    if info.card_data and hasattr(info.card_data, "license"):
        license_str = info.card_data.license or ""

    return ModelMetadata(
        source="huggingface",
        model_name=model_id.split("/")[-1],
        dataset_name=datasets[0] if datasets else "",
        framework=framework,
        task_type=task_type,
        hf_model_id=model_id,
        hf_pipeline_tag=pipeline_tag,
        hf_library=library,
        hf_tags=tags,
        hf_arxiv_ids=arxiv_ids,
        hf_datasets=datasets,
        license=license_str,
    )


def fetch_hf_dataset_metadata(dataset_id: str) -> dict[str, str]:
    """Fetch dataset metadata from HuggingFace Hub.

    Returns a dict with keys: description, text_column, split_train, split_test.
    """
    from huggingface_hub import dataset_info

    info = dataset_info(dataset_id)
    description = ""
    if info.card_data and hasattr(info.card_data, "description"):
        description = info.card_data.description or ""

    # Try to infer text column and splits from dataset card
    text_column = "text"  # sensible default for text datasets
    split_train = "train"
    split_test = "test"

    return {
        "description": description[:500],
        "text_column": text_column,
        "split_train": split_train,
        "split_test": split_test,
    }


def _hf_pipeline_to_task(pipeline_tag: str, tags: list[str]) -> str:
    """Map HuggingFace pipeline tag to paname task type."""
    mapping = {
        "text-generation": "text-generation",
        "text2text-generation": "text-generation",
        "fill-mask": "text-classification",
        "text-classification": "text-classification",
        "token-classification": "token-classification",
        "image-classification": "image-classification",
        "image-segmentation": "image-segmentation",
        "tabular-classification": "classification",
        "tabular-regression": "regression",
    }
    if pipeline_tag in mapping:
        return mapping[pipeline_tag]
    # Fallback: check tags
    if "causal-lm" in tags:
        return "text-generation"
    if "image-segmentation" in tags:
        return "image-segmentation"
    return pipeline_tag or "unknown"
