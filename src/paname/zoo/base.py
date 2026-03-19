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
    A complete auditing scenario: target model + wrapper + MIA Dataset (data with ground truth).

    Provides everything required by Paname to run inference extraction techniques.

    Access the components via the cached properties, which load on first access.

    Note :
    - ZooEntry should be kept frozen=False to allow the use of cached_property for lazy loading.
    - replace() should be avoided, as it drops the cached values.

    """

    card: ZooEntryCard

    # Required
    load_target_model: Callable[[], Any]  # -> TargetModel to audit
    load_model_wrapper: Callable[
        [Any], AbstractEstimator
    ]  # Wrapper to standardize access to signals : TargetModel -> WrappedTargetModel (use native or define specific)
    load_target_model_dataset: Callable[
        [], MIADataset
    ]  # Standardized dataset entry for Paname -> MIADataset (train = IN, test = OUT)
    dataloader_builder: DataloaderBuilder  # dataloader builder for this entry, there could be native defaults ?

    # Optional
    load_population_dataset: Optional[Callable[[], MIADataset]] = None  # -> MIADataset (OUT samples, IID)
    train_shadow_fn: Optional[Callable] = None  # train_shadow if applicable, takes MIADataset as input ?

    # Shadow model pool configuration
    n_shadow: int = 12
    shadow_cache_dir: Optional[Path] = None
    save_shadow_fn: Callable[[Any, Path], None] = joblib_save
    load_shadow_fn: Callable[[Path], Any] = joblib_load
    shadow_model_ext: str = ".joblib"

    def __post_init__(self):
        if self.shadow_cache_dir is None:
            self.shadow_cache_dir = _ROOT_PATH / "cache" / "shadow_models" / self.card.name

    def __str__(self):
        out_str = f"ZooEntry(name={self.card.name}, "
        f"modality={self.card.modality}, "
        f"task={self.card.task}, "
        f"framework={self.card.framework}) "
        return out_str

    @cached_property
    def model_wrapper(self) -> AbstractEstimator:
        """Load target model, wrap it and return."""
        return self.load_model_wrapper(self.load_target_model())

    @cached_property
    def target_model_dataset(self) -> MIADataset:
        """Load target model dataset and return."""
        return self.load_target_model_dataset()

    @cached_property
    def population_dataset(self) -> Optional[MIADataset]:
        """Load population dataset and return, or None if not defined."""
        if self.load_population_dataset is None:
            return None
        return self.load_population_dataset()

    @cached_property
    def shadow_model_pool(self) -> LocalModelShadowModelPool:
        """Train shadow models on resampled subsets and return the pool.

        Uses ``train_shadow_fn`` to train each model and
        ``load_model_wrapper`` to wrap them for signal extraction.
        The population dataset defaults to ``target_model_dataset``.
        """
        if self.train_shadow_fn is None:
            raise ValueError(
                f"Zoo entry '{self.card.name}' has no train_shadow_fn defined. Cannot build a shadow model pool."
            )

        # TODO not great, how to redirect the datasets ? Need more thinking through
        population = self.population_dataset if self.population_dataset is not None else self.target_model_dataset
        return build_local_shadow_pool(
            train_shadow=self.train_shadow_fn,
            wrap_shadow=self.load_model_wrapper,
            population_dataset=population,
            save_fn=self.save_shadow_fn,
            load_fn=self.load_shadow_fn,
            model_ext=self.shadow_model_ext,
            n_shadow=self.n_shadow,
            cache_dir=self.shadow_cache_dir,
        )
