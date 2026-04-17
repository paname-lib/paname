# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Generic, Literal, TypeVar

from paname.extraction_techniques.mia.shadow_models.local_model import LocalModelShadowModelPool
from paname.io.dataset import DataloaderBuilder, MIADataset


ModelWrapperT = TypeVar("ModelWrapperT")
BatchT = TypeVar("BatchT")


ShadowModelPoolFactory = Callable[[MIADataset, Path], LocalModelShadowModelPool]
"""Build a shadow model pool from a dataset and a cache directory."""


ShadowTrainingMode = Literal["holdout", "transductive"]
"""How shadow models are trained relative to the audit set.

- ``holdout``: shadow models train on a disjoint calibration pool; suitable for
  attack-model MIAs and the standard offline LiRA / RMIA setup.
- ``transductive``: shadow models resample IN/OUT from the audit set itself;
  suitable for online LiRA / RMIA when the non-member pool is small. NOT
  compatible with attack-model MIAs (the meta-classifier would see the audit
  records during training).
"""


@dataclass(frozen=True)
class PanameUseCase(Generic[ModelWrapperT, BatchT]):
    """Definition of a PANAME use case.

    `calibration_dataset_factory` is optional. Used for MIAs that require fitting.
    `shadow_model_pool_factory` is optional. It receives the shadow training
    dataset and a cache directory. The caller decides which dataset to pass
    (population for offline, audit for transductive/online).
    `reference_model_wrapper_factory` is optional. Used for reference-based
    MIAs that compare the audited model against a relevant reference model.
    Reference model can be chosen as an open-source alternative to the target model,
    that is as close as possible to the target model in terms of architecture and training data.
    `reference_model_wrapper_factory` is optional. Used for reference-based
    MIAs that compare the audited model against a relevant reference model.
    Reference model can be chosen as an open-source alternative to the target model,
    that is as close as possible to the target model in terms of architecture and training data.
    """

    name: str

    # Required
    model_wrapper_factory: Callable[[], ModelWrapperT]
    audit_dataset_factory: Callable[[], MIADataset]
    dataloader_builder: DataloaderBuilder[BatchT]  # NOTE: Maybe should be in dataset ?
    target_model_name: str

    # Optional
    calibration_dataset_factory: Callable[[], MIADataset] | None = None
    shadow_model_pool_factory: ShadowModelPoolFactory | None = None
    reference_model_wrapper_factory: Callable[[], ModelWrapperT] | None = None
    shadow_training_mode: ShadowTrainingMode = "holdout"
