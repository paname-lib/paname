# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from paname.extraction_techniques.mia.shadow_models.local_model import LocalModelShadowModelPool
from paname.io.dataset import DataloaderBuilder, MIADataset
from paname.signal_extraction.model_wrappers.base import AbstractModelWrapper


@dataclass(frozen=True)
class PanameUseCase:
    name: str

    # Required
    model_wrapper_factory: Callable[[], AbstractModelWrapper]
    audit_dataset_factory: Callable[[], MIADataset]  # To split auto between calibration & audit
    dataloader_builder: DataloaderBuilder  # TODO Maybe should be in dataset ?
    target_model_name: str

    # Optional
    calibration_dataset_factory: Callable[[], MIADataset] | None = None
    shadow_model_pool_factory: Callable[[Path], LocalModelShadowModelPool] | None = None
