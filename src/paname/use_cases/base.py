# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Generic, TypeVar

from paname.extraction_techniques.mia.shadow_models.local_model import LocalModelShadowModelPool
from paname.io.dataset import DataloaderBuilder, MIADataset
from paname.signal_extraction.model_wrappers.base import AbstractModelWrapper


TargetModelT = TypeVar("TargetModelT")


@dataclass(frozen=True)
class PanameUseCase(Generic[TargetModelT]):
    # Required
    target_model_factory: Callable[[], TargetModelT]
    model_wrapper_kwargs_factory: Callable[[], dict[str, Any]]
    model_wrapper: AbstractModelWrapper
    target_model_dataset_factory: Callable[[], MIADataset]  # To split auto between calibration & audit
    dataloader_builder: DataloaderBuilder  # TODO Maybe should be in dataset ?

    # Optional : calibration dataset
    calibration_model_dataset_factory: Callable[[], MIADataset] | None = None
    shadow_model_pool_config: LocalModelShadowModelPool | None = None
