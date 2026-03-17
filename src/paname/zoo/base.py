# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Any, Callable, Optional

from paname.config import _ROOT_PATH
from paname.extraction_techniques.mia.shadow_models.local_model import LocalModelShadowModelPool
from paname.io.dataset import DataloaderBuilder, MIADataset
from paname.signal_extraction.estimators.base import AbstractEstimator
from paname.zoo.utils import build_local_shadow_pool, joblib_load, joblib_save


@dataclass
class ZooEntryCard:
    """Metadata for a paname use-case zoo entry."""

    name: str
    modality: str  # "tabular" | "image" | "text" ...
    task: str  # "classification" | "regression" | "generation" ...
    framework: str  # "sklearn" | "pytorch" | "huggingface" ...
    description: str = ""
    expected_metrics: dict[str, float] = field(
        default_factory=dict
    )  # e.g. {"loss_mia_auc": 0.72, "lira_tpr@1%fpr": 0.08}


@dataclass
class ZooEntry:
    """
    A complete auditing scenario: target model + wrapper + data + ground truth.

    Provides everything required by Paname to run inference extraction techniques.

    Access the components via the cached properties, which load on first access.
    """

    card: ZooEntryCard

    # Required
    _load_target_model: Callable[[], Any]  # -> TargetModel to audit
    _load_model_wrapper: Callable[
        [Any], AbstractEstimator
    ]  # Wrapper to standardize access to signals : TargetModel -> WrappedTargetModel (use native or define specific)
    _load_target_model_dataset: Callable[
        [], MIADataset
    ]  # Standardized dataset entry for Paname -> MIADataset (train = IN, test = OUT)
    _dataloader_builder: DataloaderBuilder  # dataloader builder for this entry, there could be native defaults ?

    # Optional
    _load_population_dataset: Optional[Callable[[], MIADataset]] = None  # -> MIADataset (OUT samples, IID)
    _load_train_shadow: Optional[Callable] = None  # train_shadow if applicable, takes MIADataset as input ?

    # Shadow model pool configuration
    n_shadow: int = 12
    shadow_cache_dir: Optional[str] = None
    _save_shadow: Callable[[Any, Path], None] = joblib_save
    _load_shadow: Callable[[Path], Any] = joblib_load
    _shadow_model_ext: str = ".joblib"

    def __post_init__(self):
        if self.shadow_cache_dir is None:
            self.shadow_cache_dir = _ROOT_PATH / "cache" / "shadow_models" / self.card.name

    def __str__(self):
        return f"ZooEntry(name={self.card.name}, modality={self.card.modality}, task={self.card.task}, framework={self.card.framework})"

    @cached_property
    def model_wrapper(self) -> AbstractEstimator:
        """Load target model, wrap it and return."""
        return self._load_model_wrapper(self._load_target_model())

    @cached_property
    def target_model_dataset(self) -> MIADataset:
        """Load target model dataset and return."""
        return self._load_target_model_dataset()

    @cached_property
    def population_dataset(self) -> Optional[MIADataset]:
        """Load population dataset and return, or None if not defined."""
        if self._load_population_dataset is None:
            return None
        return self._load_population_dataset()

    @property
    def dataloader_builder(self) -> DataloaderBuilder:
        """Return the dataloader builder callable."""
        return self._dataloader_builder

    @property
    def train_shadow(self) -> Optional[Callable]:
        """Return the shadow model training callable, if defined."""
        return self._load_train_shadow

    @cached_property
    def shadow_model_pool(self) -> LocalModelShadowModelPool:
        """Train shadow models on resampled subsets and return the pool.

        Uses ``_load_train_shadow`` to train each model and
        ``_load_model_wrapper`` to wrap them for signal extraction.
        The population dataset defaults to ``target_model_dataset``.
        """
        if self._load_train_shadow is None:
            raise ValueError(
                f"Zoo entry '{self.card.name}' has no _load_train_shadow defined. " "Cannot build a shadow model pool."
            )

        # TODO not great, how to redirect the datasets ? Need more thinking through
        population = self.population_dataset if self.population_dataset is not None else self.target_model_dataset
        return build_local_shadow_pool(
            train_shadow=self._load_train_shadow,
            wrap_shadow=self._load_model_wrapper,
            population_dataset=population,
            save_fn=self._save_shadow,
            load_fn=self._load_shadow,
            model_ext=self._shadow_model_ext,
            n_shadow=self.n_shadow,
            cache_dir=self.shadow_cache_dir,
        )
