# SPDX-FileCopyrightText: 2026 PANAME Consortium (ANSSI, CNIL, Inria and PEReN)
#
# SPDX-License-Identifier: MIT

import functools
import logging
import pickle
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol, TypeVar, cast

import numpy as np
from datasets import Dataset
from sklearn.base import BaseEstimator, clone, is_classifier

from paname.extraction_techniques.mia.shadow_model_pool.base import ResamplingDetails
from paname.extraction_techniques.mia.shadow_model_pool.local_model import LocalModelShadowModelPool
from paname.io.dataset import PanameDataset, split_calibration_and_audit
from paname.io.sklearn import make_dataloader_builder_sklearn
from paname.signal_extraction.model_wrappers.base import ModelWrapperBase
from paname.use_case import PanameUseCase
from paname.utils.resampling import indices_to_mask, resampling_indices_strict_half
from paname.utils.seeding import seed_sklearn_estimator


# Bounded to ModelWrapperBase (rather than the wider EvaluableModelWrapper Protocol) so
# the wrapper can be handed directly to the shadow pool's LazyLoadModelWrapper, which
# materializes ModelWrapperBase subclasses. All concrete sklearn wrappers subclass it.
ModelWrapperT = TypeVar("ModelWrapperT", bound="ModelWrapperBase")

logger = logging.getLogger(f"paname.{__name__}")


class SklearnModel(Protocol):
    def fit(self, X: Any, y: Any) -> Any: ...
    def score(self, X: Any, y: Any) -> float: ...


def get_x_y_from_mia_dataset(mia_dataset: PanameDataset) -> tuple[np.ndarray, np.ndarray]:
    hf_dataset = cast(Dataset, mia_dataset.ds)
    X = hf_dataset.with_format("numpy")[:]["x"]
    y = hf_dataset.with_format("numpy")[:]["y"]
    return X, y


def _build_target_model(
    model_blueprint: BaseEstimator,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray | None = None,
    y_test: np.ndarray | None = None,
    metric_name: str = "score",
    seed: int | None = None,
) -> Any:
    target_model = cast(BaseEstimator, clone(model_blueprint))
    seed_sklearn_estimator(target_model, seed)
    target_model = cast(SklearnModel, target_model)
    target_model.fit(X_train, y_train)

    if X_test is not None and y_test is not None:
        train_score = target_model.score(X_train, y_train)
        test_score = target_model.score(X_test, y_test)
        logger.info(
            "Target model trained. Train %s: %.3f, Test %s: %.3f", metric_name, train_score, metric_name, test_score
        )

    return target_model


def _train_shadow_models(
    X: np.ndarray,
    y: np.ndarray,
    root_dir_shadow: Path,
    model_blueprint: BaseEstimator,
    n_shadow_models: int,
    seed: int,
    model_name: str,
) -> tuple[list[Path], list[list[bool]]]:
    n_samples = len(X)
    indices_list = resampling_indices_strict_half(n_shadow_models, n_samples, seed=seed)
    membership_masks = [indices_to_mask(idx, n_samples) for idx in indices_list]

    model_paths: list[Path] = []
    for i, member_indices in enumerate(indices_list):
        shadow = cast(BaseEstimator, clone(model_blueprint))
        seed_sklearn_estimator(shadow, seed + i + 1)
        shadow = cast(SklearnModel, shadow)
        shadow.fit(X[member_indices], y[member_indices])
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
    dataset_factory: Callable[[], PanameDataset],
    metric_name: str | None = None,
    n_shadow_models: int = 6,
    seed: int | None = None,
    *,
    random_state: int | None = None,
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
        The model wrapper class (SklearnClassifierWrapper or SklearnRegressorWrapper).
    dataset_factory : Callable[[], PanameDataset]
        A callable returning a PanameDataset (members first, then non-members).
    metric_name : str or None, default=None
        Metric name for logging. Defaults to "acc" for classifiers, "R2" for regressors.
    n_shadow_models : int, default=6
        Number of shadow models to train.
    seed : int or None, default=None
        Base seed for target model training, dataset resampling and shadow model training.
        Defaults to 0 when neither seed nor the legacy random_state is supplied.
    random_state : int or None, default=None
        Deprecated alias for seed.

    Returns
    -------
    PanameUseCase
        A fully configured use case ready for MIA evaluation.
    """
    if seed is not None and random_state is not None:
        raise ValueError("Pass only 'seed'; 'random_state' is a deprecated alias.")
    if random_state is not None:
        warnings.warn("'random_state' is deprecated; use 'seed' instead.", DeprecationWarning, stacklevel=2)
        seed = random_state
    if seed is None:
        seed = 0

    if metric_name is None:
        metric_name = "acc" if is_classifier(model_blueprint) else "R2"

    @functools.lru_cache(maxsize=1)
    def _get_dataset() -> PanameDataset:
        return dataset_factory()

    @functools.lru_cache(maxsize=1)
    def _get_split_datasets() -> tuple[PanameDataset, PanameDataset]:
        return split_calibration_and_audit(_get_dataset())

    def _load_calibration_dataset() -> PanameDataset:
        return _get_split_datasets()[0]

    def _load_audit_dataset() -> PanameDataset:
        return _get_split_datasets()[1]

    def _load_model_wrapper() -> ModelWrapperT:
        mia_dataset = _get_dataset()
        X_all, y_all = get_x_y_from_mia_dataset(mia_dataset)
        membership = mia_dataset.membership
        X_train, y_train = X_all[membership == 1], y_all[membership == 1]
        X_test, y_test = X_all[membership == 0], y_all[membership == 0]
        target_model = _build_target_model(model_blueprint, X_train, y_train, X_test, y_test, metric_name, seed)
        return wrapper_class(target_model)  # type: ignore

    def _build_shadow_pool(
        dataset: PanameDataset, root_dir_shadow: Path, run_seed: int | None = None
    ) -> LocalModelShadowModelPool:
        root_dir_shadow.mkdir(parents=True, exist_ok=True)
        X, y = get_x_y_from_mia_dataset(dataset)
        model_paths, membership_masks = _train_shadow_models(
            X,
            y,
            root_dir_shadow,
            model_blueprint,
            n_shadow_models,
            seed if run_seed is None else run_seed,
            model_name,
        )
        return LocalModelShadowModelPool(
            resampling_details=ResamplingDetails(membership_masks=membership_masks),
            model_paths=model_paths,
            model_loader=lambda path: pickle.load(open(path, "rb")),
            model_wrapper=wrapper_class,
        )

    return PanameUseCase(
        name=f"{dataset_name}_{model_name}",
        model_wrapper_factory=_load_model_wrapper,
        calibration_dataset_factory=_load_calibration_dataset,
        audit_dataset_factory=_load_audit_dataset,
        dataloader_builder=make_dataloader_builder_sklearn(seed=seed),
        target_model_name=model_name,
        seed=seed,
        shadow_model_pool_factory=_build_shadow_pool,
    )
