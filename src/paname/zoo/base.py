from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Optional

from paname.config import ROOT_PATH
from paname.extraction_techniques.mia.shadow_models.local_model import LocalModelShadowModelPool
from paname.io.dataset import DataloaderBuilder, MIADataset
from paname.signal_extraction.estimators.base import AbstractEstimator
from paname.zoo.utils import build_shadow_pool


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

    Provides everything requires by Paname to run inference extraction techniques.

    Access the components via the properties, which will load and cache them on first access.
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

    def __post_init__(self):
        self._cached_model_wrapper = None
        self._cached_target_model_dataset = None
        self._cached_population_dataset = None
        self._cached_shadow_model_pool = None

        if self.shadow_cache_dir is None:
            self.shadow_cache_dir = ROOT_PATH / "cache" / "shadow_models" / self.card.name

    def __str__(self):
        return f"ZooEntry(name={self.card.name}, modality={self.card.modality}, task={self.card.task}, framework={self.card.framework})"

    @property
    def model_wrapper(self) -> AbstractEstimator:
        """Load target model, wrap it, cache and return."""
        if self._cached_model_wrapper is None:
            model = self._load_target_model()
            self._cached_model_wrapper = self._load_model_wrapper(model)
        return self._cached_model_wrapper

    @property
    def target_model_dataset(self) -> MIADataset:
        """Load target model dataset, cache and return."""
        if self._cached_target_model_dataset is None:
            self._cached_target_model_dataset = self._load_target_model_dataset()
        return self._cached_target_model_dataset

    @property
    def population_dataset(self) -> Optional[MIADataset]:
        """Load population dataset, cache and return."""
        if self._cached_population_dataset is None and self._load_population_dataset is not None:
            self._cached_population_dataset = self._load_population_dataset()
        return self._cached_population_dataset

    @property
    def dataloader_builder(self) -> DataloaderBuilder:
        """Return the dataloader builder callable."""
        return self._dataloader_builder

    @property
    def train_shadow(self) -> Optional[Callable]:
        """Return the shadow model training callable, if defined."""
        return self._load_train_shadow

    @property
    def shadow_model_pool(self) -> LocalModelShadowModelPool:
        """Train shadow models on resampled subsets, cache and return the pool.

        Uses ``_load_train_shadow`` to train each model and
        ``_load_model_wrapper`` to wrap them for signal extraction.
        The population dataset defaults to ``target_model_dataset``.
        """
        if self._cached_shadow_model_pool is None:
            if self._load_train_shadow is None:
                raise ValueError(
                    f"Zoo entry '{self.card.name}' has no _load_train_shadow defined. "
                    "Cannot build a shadow model pool."
                )

            population = self.population_dataset if self.population_dataset is not None else self.target_model_dataset
            self._cached_shadow_model_pool = build_shadow_pool(
                train_shadow=self._load_train_shadow,
                wrap_shadow=self._load_model_wrapper,
                population_dataset=population,
                n_shadow=self.n_shadow,
                cache_dir=self.shadow_cache_dir,
            )
        return self._cached_shadow_model_pool
