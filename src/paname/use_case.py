# SPDX-FileCopyrightText: 2026 PANAME Consortium (ANSSI, CNIL, Inria and PEReN)
#
# SPDX-License-Identifier: MIT

"""Use case definition bundling a model, datasets and dataloader.

This module provides :class:`PanameUseCase`, the dataclass that groups
everything needed to run an audit on a target model — its wrapper factory, the
audit (and optional calibration / shadow / reference) dataset factories, and
the dataloader builder — plus :class:`ShadowModelPoolFactory` for building
shadow model pools.
"""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Generic, Protocol

from paname.extraction_techniques.mia.shadow_model_pool.local_model import LocalModelShadowModelPool
from paname.io.dataset import DataloaderBuilder, PanameDataset
from paname.typing import BatchT, ModelWrapperT


class ShadowModelPoolFactory(Protocol):
    """Build a shadow pool, optionally overriding its configured training seed."""

    def __call__(
        self, dataset: PanameDataset, root_dir_shadow: Path, run_seed: int | None = None
    ) -> LocalModelShadowModelPool: ...


@dataclass(frozen=True)
class PanameUseCase(Generic[ModelWrapperT, BatchT]):
    """Definition of a PANAME use case.

    `calibration_dataset_factory` is optional. Used for MIAs that require fitting.
    `shadow_model_pool_factory` is optional. It receives the shadow training
    dataset, a cache directory, and an optional seed override. The caller decides which dataset to pass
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
    audit_dataset_factory: Callable[[], PanameDataset]
    dataloader_builder: DataloaderBuilder[BatchT]  # NOTE: Maybe should be in dataset ?
    target_model_name: str

    # Optional
    calibration_dataset_factory: Callable[[], PanameDataset] | None = None
    shadow_model_pool_factory: ShadowModelPoolFactory | None = None
    reference_model_wrapper_factory: Callable[[], ModelWrapperT] | None = None
    seed: int | None = None
