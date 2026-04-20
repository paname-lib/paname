# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Generate use case .py files, model cards, and register them in run_mia.py."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path

from jinja2 import Environment

from paname.use_case_generator.metadata import ModelMetadata
from paname.use_case_generator.templates import (
    HF_CAUSAL_LM_MIMIR_USE_CASE_TEMPLATE,
    HF_CAUSAL_LM_USE_CASE_TEMPLATE,
    HF_CAUSAL_LM_WITH_DATASET_USE_CASE_TEMPLATE,
    MODEL_CARD_TEMPLATE,
    SKLEARN_OPENML_USE_CASE_TEMPLATE,
)


logger = logging.getLogger(__name__)

USE_CASES_DIR = Path(__file__).resolve().parent.parent / "use_cases"
SCRIPTS_DIR = Path(__file__).resolve().parent.parent.parent.parent / "scripts"
MODEL_CARDS_DIR = Path(__file__).resolve().parent.parent.parent.parent / "model_cards"

# Known sklearn model imports
SKLEARN_MODEL_IMPORTS: dict[str, str] = {
    "GradientBoostingClassifier": "sklearn.ensemble",
    "GradientBoostingRegressor": "sklearn.ensemble",
    "RandomForestClassifier": "sklearn.ensemble",
    "RandomForestRegressor": "sklearn.ensemble",
    "AdaBoostClassifier": "sklearn.ensemble",
    "AdaBoostRegressor": "sklearn.ensemble",
    "ExtraTreesClassifier": "sklearn.ensemble",
    "ExtraTreesRegressor": "sklearn.ensemble",
    "LogisticRegression": "sklearn.linear_model",
    "Ridge": "sklearn.linear_model",
    "Lasso": "sklearn.linear_model",
    "SGDClassifier": "sklearn.linear_model",
    "SVC": "sklearn.svm",
    "SVR": "sklearn.svm",
    "DecisionTreeClassifier": "sklearn.tree",
    "DecisionTreeRegressor": "sklearn.tree",
    "KNeighborsClassifier": "sklearn.neighbors",
    "KNeighborsRegressor": "sklearn.neighbors",
    "MLPClassifier": "sklearn.neural_network",
    "MLPRegressor": "sklearn.neural_network",
    "XGBClassifier": "xgboost",
    "XGBRegressor": "xgboost",
}

# Default model kwargs per model class
DEFAULT_MODEL_KWARGS: dict[str, dict[str, object]] = {
    "GradientBoostingClassifier": {"n_estimators": 100, "max_depth": 5, "random_state": 0},
    "GradientBoostingRegressor": {"n_estimators": 100, "max_depth": 5, "random_state": 0},
    "RandomForestClassifier": {"n_estimators": 100, "max_depth": 10, "random_state": 0},
    "RandomForestRegressor": {"n_estimators": 100, "max_depth": 10, "random_state": 0},
    "LogisticRegression": {"max_iter": 1000, "random_state": 0},
    "MLPClassifier": {"hidden_layer_sizes": (100,), "max_iter": 500, "random_state": 0},
    "DecisionTreeClassifier": {"max_depth": 10, "random_state": 0},
    "XGBClassifier": {"n_estimators": 100, "max_depth": 5, "random_state": 0},
}


def _to_snake_case(name: str) -> str:
    """Convert a dataset name like 'adult' or 'Credit-G' to snake_case."""
    s = re.sub(r"[^a-zA-Z0-9]", "_", name)
    s = re.sub(r"_+", "_", s).strip("_").lower()
    return s


def _to_constant_name(dataset_name: str, model_name: str) -> str:
    ds = _to_snake_case(dataset_name).upper()
    model = _to_snake_case(model_name).upper()
    return f"SKLEARN_OPENML_{ds}_{model}"


def _to_hf_constant_name(model_id: str) -> str:
    name = model_id.replace("/", "_").replace("-", "_").upper()
    return name


def _format_model_kwargs(model_name: str, extra_kwargs: dict[str, object] | None = None) -> str:
    kwargs = DEFAULT_MODEL_KWARGS.get(model_name, {"random_state": 0})
    if extra_kwargs:
        kwargs = {**kwargs, **extra_kwargs}
    return ", ".join(f"{k}={v!r}" for k, v in kwargs.items())


def generate_sklearn_openml_use_case(
    metadata: ModelMetadata,
    n_members: int = 500,
    n_non_members: int = 1500,
    model_kwargs: dict[str, object] | None = None,
) -> tuple[str, str, str]:
    """Generate a sklearn/OpenML use case .py file, model card, and constant name.

    Returns
    -------
    tuple[str, str, str]
        (use_case_code, model_card_markdown, constant_name)
    """
    env = Environment(keep_trailing_newline=True)
    constant_name = _to_constant_name(metadata.dataset_name, metadata.model_name)
    model_import = SKLEARN_MODEL_IMPORTS.get(metadata.model_name, "sklearn.ensemble")

    use_case_code = env.from_string(SKLEARN_OPENML_USE_CASE_TEMPLATE).render(
        metadata=metadata,
        task_type=metadata.task_type,
        constant_name=constant_name,
        model_import_module=model_import,
        model_kwargs_str=_format_model_kwargs(metadata.model_name, model_kwargs),
        n_members=n_members,
        n_non_members=n_non_members,
    )

    model_card = env.from_string(MODEL_CARD_TEMPLATE).render(
        metadata=metadata,
        constant_name=constant_name,
    )

    return use_case_code, model_card, constant_name


@dataclass
class MimirUseCaseConfig:
    """Parameters for MIMIR-style use case generation."""

    member_dataset_id: str
    member_split: str = "train"
    non_member_dataset_id: str = ""
    non_member_split: str = "validation"
    text_column: str = "text"
    pile_subset: str | None = None
    n_samples: int = 100
    min_len: int = 100
    max_len: int = 200


def generate_hf_mimir_use_case(
    metadata: ModelMetadata,
    mimir_config: MimirUseCaseConfig,
) -> tuple[str, str, str]:
    """Generate a HuggingFace causal LM use case with MIMIR-compatible data preparation.

    MIMIR methodology:
    - Length filtering (min_len..max_len whitespace tokens)
    - Truncation + BERT mask-model length check (<=512 tokens)
    - Deduplication of truncated texts
    - Optional per-subset filtering for The Pile

    Returns
    -------
    tuple[str, str, str]
        (use_case_code, model_card_markdown, constant_name)
    """
    env = Environment(keep_trailing_newline=True)
    constant_name = _to_hf_constant_name(metadata.hf_model_id)
    if mimir_config.pile_subset:
        constant_name += f"_{_to_snake_case(mimir_config.pile_subset).upper()}"
    use_case_name = _to_snake_case(metadata.model_name)

    non_member_dataset = mimir_config.non_member_dataset_id or mimir_config.member_dataset_id

    use_case_code = env.from_string(HF_CAUSAL_LM_MIMIR_USE_CASE_TEMPLATE).render(
        metadata=metadata,
        constant_name=constant_name,
        use_case_name=use_case_name,
        member_dataset_id=mimir_config.member_dataset_id,
        member_split=mimir_config.member_split,
        non_member_dataset_id=non_member_dataset,
        non_member_split=mimir_config.non_member_split,
        text_column=mimir_config.text_column,
        pile_subset=mimir_config.pile_subset,
        n_samples=mimir_config.n_samples,
        min_len=mimir_config.min_len,
        max_len=mimir_config.max_len,
    )

    # Enrich metadata for model card
    metadata.hf_dataset_id = mimir_config.member_dataset_id
    if "2402.07841" not in metadata.hf_arxiv_ids:
        metadata.hf_arxiv_ids.append("2402.07841")

    model_card = env.from_string(MODEL_CARD_TEMPLATE).render(
        metadata=metadata,
        constant_name=constant_name,
    )

    return use_case_code, model_card, constant_name


def generate_hf_causal_lm_with_dataset_use_case(
    metadata: ModelMetadata,
    n_members: int = 50,
    n_non_members: int = 50,
) -> tuple[str, str, str]:
    """Generate a HuggingFace causal LM use case with a known dataset.

    Uses train split as members and test/validation as non-members.

    Returns
    -------
    tuple[str, str, str]
        (use_case_code, model_card_markdown, constant_name)
    """
    env = Environment(keep_trailing_newline=True)
    constant_name = _to_hf_constant_name(metadata.hf_model_id)
    use_case_name = _to_snake_case(metadata.model_name)

    use_case_code = env.from_string(HF_CAUSAL_LM_WITH_DATASET_USE_CASE_TEMPLATE).render(
        metadata=metadata,
        constant_name=constant_name,
        use_case_name=use_case_name,
        n_members=n_members,
        n_non_members=n_non_members,
    )

    model_card = env.from_string(MODEL_CARD_TEMPLATE).render(
        metadata=metadata,
        constant_name=constant_name,
    )

    return use_case_code, model_card, constant_name


def generate_hf_causal_lm_use_case(metadata: ModelMetadata) -> tuple[str, str, str]:
    """Generate a HuggingFace causal LM use case .py file and model card.

    The generated use case includes a TODO for the audit dataset, since membership
    annotation is model-specific.

    Returns
    -------
    tuple[str, str, str]
        (use_case_code, model_card_markdown, constant_name)
    """
    env = Environment(keep_trailing_newline=True)
    constant_name = _to_hf_constant_name(metadata.hf_model_id)
    use_case_name = _to_snake_case(metadata.model_name)

    use_case_code = env.from_string(HF_CAUSAL_LM_USE_CASE_TEMPLATE).render(
        metadata=metadata,
        constant_name=constant_name,
        use_case_name=use_case_name,
    )

    model_card = env.from_string(MODEL_CARD_TEMPLATE).render(
        metadata=metadata,
        constant_name=constant_name,
    )

    return use_case_code, model_card, constant_name


def write_use_case(
    use_case_code: str,
    model_card: str,
    constant_name: str,
    filename: str,
) -> tuple[Path, Path]:
    """Write the generated files to disk.

    Parameters
    ----------
    use_case_code : str
        Python source code for the use case module.
    model_card : str
        Markdown content for the model card.
    constant_name : str
        The Python constant name (e.g. SKLEARN_OPENML_ADULT_GRADIENTBOOSTINGCLASSIFIER).
    filename : str
        Base filename without extension (e.g. "sklearn_openml_adult").

    Returns
    -------
    tuple[Path, Path]
        (use_case_path, model_card_path)
    """
    use_case_path = USE_CASES_DIR / f"{filename}.py"
    use_case_path.write_text(use_case_code)
    logger.info(f"Written use case: {use_case_path}")

    MODEL_CARDS_DIR.mkdir(parents=True, exist_ok=True)
    model_card_path = MODEL_CARDS_DIR / f"{filename}.md"
    model_card_path.write_text(model_card)
    logger.info(f"Written model card: {model_card_path}")

    return use_case_path, model_card_path


def register_use_case(constant_name: str, module_name: str, variable_name: str) -> bool:
    """Add the use case to run_mia.py registry.

    Inserts the import and adds the constant to both ``PanameUseCaseName``
    and ``PANAME_USE_CASE_REGISTRY``.

    Returns True if registration succeeded, False if already registered.
    """
    run_mia_path = SCRIPTS_DIR / "run_mia.py"
    content = run_mia_path.read_text()

    if constant_name in content:
        logger.info(f"{constant_name} already registered in run_mia.py")
        return False

    # Add import — insert after the last use_cases import line
    import_line = f"from paname.use_cases.{module_name} import {variable_name}"
    last_use_case_import = max(
        (m.end() for m in re.finditer(r"^from paname\.use_cases\..+ import .+$", content, re.MULTILINE)),
        default=None,
    )
    if last_use_case_import is not None:
        content = content[:last_use_case_import] + "\n" + import_line + content[last_use_case_import:]

    # Add to PanameUseCaseName Literal
    content = content.replace(
        '    "SEGFORMER_CITYSCAPES",\n]',
        f'    "SEGFORMER_CITYSCAPES",\n    "{constant_name}",\n]',
    )

    # Add to PANAME_USE_CASE_REGISTRY dict
    content = content.replace(
        '    "SEGFORMER_CITYSCAPES": SEGFORMER_CITYSCAPES,\n}',
        f'    "SEGFORMER_CITYSCAPES": SEGFORMER_CITYSCAPES,\n    "{constant_name}": {variable_name},\n}}',
    )

    run_mia_path.write_text(content)
    logger.info(f"Registered {constant_name} in {run_mia_path}")
    return True
