# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

import functools
import logging
import pickle
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol, TypeVar, cast

import numpy as np
import pandas as pd
from datasets import Dataset as ArrowDataset
from datasets import concatenate_datasets
from sklearn.base import BaseEstimator, clone, is_classifier
from torch.utils.data import DataLoader

from paname.extraction_techniques.mia.shadow_models.base import ResamplingDetails
from paname.extraction_techniques.mia.shadow_models.local_model import LocalModelShadowModelPool
from paname.io.dataset import MIADataset
from paname.use_cases.base import PanameUseCase, ShadowTrainingMode
from paname.utils.resampling import indices_to_mask, resampling_indices_strict_half


ModelWrapperT = TypeVar("ModelWrapperT")

logger = logging.getLogger(name="paname")

ScikitBatch = tuple[np.ndarray, np.ndarray]
FULL_DATASET_BATCH_SIZE = -1


class ScikitLearnModel(Protocol):
    def fit(self, X: Any, y: Any) -> Any: ...
    def score(self, X: Any, y: Any) -> float: ...


def sklearn_dataloader_builder(
    dataset: MIADataset,
    batch_size: int = FULL_DATASET_BATCH_SIZE,
) -> DataLoader:
    """Build a scikit-compatible dataloader.

    ``FULL_DATASET_BATCH_SIZE=-1`` is default behavior of loading the whole
    dataset in a single batch, which is more consistent with sklearn use-cases.

    Parameters
    ----------
    dataset : MIADataset
        The dataset to load.
    batch_size : int, default=-1
        Batch size. -1 loads the whole dataset in a single batch.

    Returns
    -------
    DataLoader
        A PyTorch DataLoader yielding ``(X, y)`` numpy array tuples.
    """

    if batch_size == FULL_DATASET_BATCH_SIZE:
        batch_size = len(dataset)

    def collate(batch: list[dict]) -> ScikitBatch:
        x_batch = pd.DataFrame([item["x"] for item in batch])
        y_batch = np.array([item["y"] for item in batch])
        return x_batch, y_batch

    """
    def collate(batch: Any) -> ScikitBatch:
        x_batch = np.array([item["x"] for item in batch])
        y_batch = np.array([item["y"] for item in batch])
        return x_batch, y_batch
    """

    arrow_ds = dataset.huggingface_dataset
    return DataLoader(
        arrow_ds,  # type: ignore
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        collate_fn=collate,
    )


def build_mia_dataset_from_x_y_membership(X: np.ndarray, y: np.ndarray, membership: list[bool]) -> MIADataset:
    return MIADataset(ArrowDataset.from_dict({"x": X, "y": y, "membership": membership}))


def get_x_y_from_mia_dataset(mia_dataset) -> tuple[np.ndarray | pd.DataFrame, np.ndarray]:
    """Extracts X and y, preserving Pandas DataFrames for mixed-type tabular data."""

    X_raw = mia_dataset["x"]

    # If Hugging Face returned an Arrow Struct (list of dictionaries),
    # it means the dataset has named columns/mixed types. We MUST reconstruct a DataFrame.
    if len(X_raw) > 0 and isinstance(X_raw[0], dict):
        records = []
        for row in X_raw:
            clean_row = {}
            for k, v in row.items():
                # Unpack 0-dimensional PyArrow arrays (e.g. array(35) -> 35)
                if isinstance(v, np.ndarray) and v.ndim == 0:
                    clean_row[k] = v.item()
                else:
                    clean_row[k] = v
            records.append(clean_row)

        X_all = pd.DataFrame(records)
    else:
        # Standard homogeneous numerical data
        X_all = np.array(X_raw)

    y_all = np.array(mia_dataset["y"])

    return X_all, y_all


"""
def get_x_y_from_mia_dataset(mia_dataset: MIADataset) -> tuple[np.ndarray, np.ndarray]:
    X = np.stack(mia_dataset.huggingface_dataset.with_format("numpy")["x"])
    y = np.stack(mia_dataset.huggingface_dataset.with_format("numpy")["y"])
    return X, y
"""


def _build_offline_calibration_and_audit(whole_dataset: MIADataset) -> tuple[MIADataset, MIADataset]:
    """Build the offline calibration and audit datasets from the whole dataset.

    Takes a balanced split of in/out samples for both the calibration and audit datasets.
    We could consider other strategies for automatic split :
    - Population is out only (corresponds to LiRA/RMIA use-case). But still works if there are in members.

    Parameters
    ----------
    whole_dataset : MIADataset
        Full dataset containing both members and non-members.

    Returns
    -------
    tuple[MIADataset, MIADataset]
        ``(calibration_dataset, audit_dataset)`` — each with a balanced member/non-member split.
    """

    dataset_members = MIADataset(whole_dataset.huggingface_dataset.filter(lambda x: x["membership"] == 1))
    dataset_nonmembers = MIADataset(whole_dataset.huggingface_dataset.filter(lambda x: x["membership"] == 0))
    n_members = len(dataset_members)
    n_nonmembers = len(dataset_nonmembers)

    # First half of both members and non-members for calibration
    dataset_calibration = MIADataset(
        concatenate_datasets(
            [
                dataset_members.huggingface_dataset.select(range(n_members // 2)),
                dataset_nonmembers.huggingface_dataset.select(range(n_nonmembers // 2)),
            ]
        )
    )

    # Second half of both members and non-members for audit
    dataset_audit = MIADataset(
        concatenate_datasets(
            [
                dataset_members.huggingface_dataset.select(range(n_members // 2, n_members)),
                dataset_nonmembers.huggingface_dataset.select(range(n_nonmembers // 2, n_nonmembers)),
            ]
        )
    )

    return dataset_calibration, dataset_audit


def _build_target_model(
    model_blueprint: BaseEstimator,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray | None = None,
    y_test: np.ndarray | None = None,
    metric_name: str = "score",
) -> Any:
    target_model = clone(model_blueprint)

    target_model = cast(ScikitLearnModel, clone(model_blueprint))
    target_model.fit(X_train, y_train)

    if X_test is not None and y_test is not None:
        train_score = target_model.score(X_train, y_train)
        test_score = target_model.score(X_test, y_test)
        logger.info(
            f"Target model trained. Train {metric_name}: {train_score:.3f}, Test {metric_name}: {test_score:.3f}"
        )

    return target_model


def _train_shadow_models(
    X: np.ndarray,
    y: np.ndarray,
    root_dir_shadow: Path,
    model_blueprint: BaseEstimator,
    n_shadow_models: int,
    random_state: int,
    model_name: str,
    metric_name: str = "score",
) -> tuple[list[Path], list[list[bool]]]:
    n_samples = len(X)
    indices_list = resampling_indices_strict_half(n_shadow_models, n_samples)
    membership_masks = [indices_to_mask(idx, n_samples) for idx in indices_list]

    model_paths: list[Path] = []
    for i, member_indices in enumerate(indices_list):
        shadow = clone(model_blueprint)

        non_members_indices = np.setdiff1d(np.arange(n_samples), member_indices)

        shadow = cast(ScikitLearnModel, clone(model_blueprint))
        if hasattr(shadow, "random_state"):  # NOTE: does not work for pipelines
            shadow.set_params(random_state=random_state + i + 1)

        # Handling both numpy array or pandas dataframe inputs #TODO type the batch ?
        if type(X) == pd.DataFrame:
            X_train, y_train = X.iloc[member_indices], y[member_indices]
            X_test, y_test = X.iloc[non_members_indices], y[non_members_indices]
        elif type(X) == np.ndarray:
            X_train, y_train = X[member_indices], y[member_indices]
            X_test, y_test = X[non_members_indices], y[non_members_indices]
        else:
            raise ValueError(f"Unsupported type for X: {type(X)}. Expected pd.DataFrame or np.ndarray.")

        shadow.fit(X_train, y_train)  # type: ignore

        if X_test is not None and y_test is not None:
            train_score = shadow.score(X_train, y_train)
            test_score = shadow.score(X_test, y_test)
            logger.info(
                f"Target model trained. Train {metric_name}: {train_score:.3f}, Test {metric_name}: {test_score:.3f}"
            )

        shadow_model_path = root_dir_shadow / f"{model_name}_shadow_{i}_n={len(indices_list)}.pkl"
        with open(shadow_model_path, "wb") as f:
            pickle.dump(shadow, f)
        model_paths.append(shadow_model_path)

    return model_paths, membership_masks


def build_sklearn_use_case(
    dataset_name: str,
    model_name: str,
    model_blueprint: Any,
    wrapper_class: type[ModelWrapperT],
    dataset_factory: Callable[[], MIADataset],
    metric_name: str | None = None,
    n_shadow_models: int = 6,
    random_state: int = 0,
    shadow_training_mode: ShadowTrainingMode = "holdout",
) -> PanameUseCase:
    """Build a PanameUseCase from an sklearn model blueprint and a dataset factory.

    Parameters
    ----------
    dataset_name : str
        Name of the dataset (e.g. "synthetic-classification", "iris").
    model_name : str
        Name of the model (e.g. "GradientBoostingClassifier").
    model_blueprint : estimator
        An unfitted sklearn estimator instance used as blueprint.
    wrapper_class : type[ModelWrapperT]
        The model wrapper class (ScikitClassifierWrapper or ScikitRegressorWrapper).
    dataset_factory : Callable[[], MIADataset]
        A callable returning an MIADataset (members first, then non-members).
    metric_name : str or None, default=None
        Metric name for logging. Defaults to "acc" for classifiers, "R2" for regressors.
    n_shadow_models : int, default=6
        Number of shadow models to train.
    random_state : int, default=0
        Base random state for shadow model training.
    shadow_training_mode : {"holdout", "transductive"}, default="holdout"
        - ``holdout``: split the dataset 50/50 into a disjoint calibration pool
          (used for shadow training) and an audit pool. Compatible with all MIAs.
        - ``transductive``: skip the split — both the audit and shadow-training
          factories return the full dataset, and each shadow model resamples
          IN/OUT from it. Appropriate for LiRA/RMIA when the non-member pool
          is small (e.g. OpenML 10-fold CV tasks with 90/10 splits). NOT
          compatible with attack-model MIAs.

    Returns
    -------
    PanameUseCase
        A fully configured use case ready for MIA evaluation.
    """
    if metric_name is None:
        metric_name = "acc" if is_classifier(model_blueprint) else "R2"

    @functools.lru_cache(maxsize=1)
    def _get_dataset() -> MIADataset:
        return dataset_factory()

    @functools.lru_cache(maxsize=1)
    def _get_split_datasets() -> tuple[MIADataset, MIADataset]:
        return _build_offline_calibration_and_audit(_get_dataset())

    def _load_calibration_dataset() -> MIADataset:
        if shadow_training_mode == "transductive":
            return _get_dataset()
        return _get_split_datasets()[0]

    def _load_audit_dataset() -> MIADataset:
        if shadow_training_mode == "transductive":
            return _get_dataset()
        return _get_split_datasets()[1]

    def _load_model_wrapper() -> ModelWrapperT:
        mia_dataset = _get_dataset()
        X_all, y_all = get_x_y_from_mia_dataset(mia_dataset)
        membership = np.array(mia_dataset["membership"])
        X_train, y_train = X_all[membership == 1], y_all[membership == 1]
        X_test, y_test = X_all[membership == 0], y_all[membership == 0]
        target_model = _build_target_model(model_blueprint, X_train, y_train, X_test, y_test, metric_name)
        return wrapper_class(target_model)  # type: ignore

    def _build_shadow_pool(dataset: MIADataset, root_dir_shadow: Path) -> LocalModelShadowModelPool:
        root_dir_shadow.mkdir(parents=True, exist_ok=True)
        X, y = get_x_y_from_mia_dataset(dataset)
        model_paths, membership_masks = _train_shadow_models(
            X,
            y,
            root_dir_shadow,
            model_blueprint,
            n_shadow_models,
            random_state,
            model_name,
        )
        return LocalModelShadowModelPool(
            resampling_details=ResamplingDetails(membership_masks=membership_masks),
            model_paths=model_paths,
            model_loader=lambda path: pickle.load(open(path, "rb")),
            model_wrapper=lambda model: wrapper_class(model),  # type: ignore
        )

    return PanameUseCase(
        name=f"{dataset_name}_{model_name}",
        model_wrapper_factory=_load_model_wrapper,
        calibration_dataset_factory=_load_calibration_dataset,
        audit_dataset_factory=_load_audit_dataset,
        dataloader_builder=sklearn_dataloader_builder,
        target_model_name=model_name,
        shadow_model_pool_factory=_build_shadow_pool,
        shadow_training_mode=shadow_training_mode,
    )
