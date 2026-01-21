# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

from pathlib import Path
from typing import Any, List, Protocol, runtime_checkable

import numpy as np
from pydantic import Field, model_validator
from typing_extensions import Self

from paname.attacks.mia.utils.shadow_model_pool import ShadowDatasetMetadata, ShadowModelPool, ShadowModelPoolInfos
from paname.io.dataset import DataloaderBuilder, MIADataset


Signal = np.ndarray


class LocalModelShadowModelPoolInfos(ShadowModelPoolInfos):
    """
    State of a Local Models - Shadow Model Pool (model paths as well).
    """

    # Shadow Model + Indices Registry (Specific to Local Model)
    model_paths: List[str] = Field(default_factory=list)

    @classmethod
    def from_pretrained_models(
        cls,
        dataset_name: str,
        dataset: MIADataset,
        model_paths: List[str],
        membership_indices: List[List[int]],
    ) -> "LocalModelShadowModelPoolInfos":
        """Factory. Use @model_validator(mode='before') ?"""
        return cls(
            dataset_metadata=ShadowDatasetMetadata.from_dataset(dataset_name, dataset),
            model_paths=model_paths,
            membership_indices=membership_indices,
        )

    @model_validator(mode="after")
    def _check_registry_consistency(self) -> Self:
        """Ensure same number of models & indices list"""

        if len(self.model_paths) != len(self.membership_indices):
            raise ValueError(
                f"Registry Mismatch: {len(self.model_paths)} paths vs " f"{len(self.membership_indices)} index sets."
            )
        return self


@runtime_checkable
class LocalModelSerializer(Protocol):
    """
    Save/Load interface for Local Models. Needed by the LocalModelShadowModelPool.
    """

    extension: str
    is_directory: bool

    def save(self, model: Any, path: Path) -> None:
        """Saves the model to the specific path."""
        ...

    def load(self, path: Path) -> Any:
        """Loads and returns the model from the path."""


class LocalModelShadowModelPool(ShadowModelPool):

    def __init__(
        self,
        shadow_model_pool_infos: LocalModelShadowModelPoolInfos,
        wrapper_class,
        model_serializer: LocalModelSerializer,
    ):
        # TODO LATER : native fit when user trainig loop is provided ?
        self.shadow_model_pool_infos = shadow_model_pool_infos  # TODO use super() ?
        self.wrapper_class = wrapper_class
        self.model_serializer = model_serializer

    def _assert_is_shadow_training_dataset(self, dataset: MIADataset) -> None:
        expected_hash = self.shadow_model_pool_infos.dataset_metadata.fingerprint
        if expected_hash and dataset.fingerprint != expected_hash:
            raise ValueError(
                f"Dataset fingerprint mismatch between ShadowPool {expected_hash} and Input {dataset.fingerprint}"
            )

    def _extract_shadow_signal_from_dataset(
        self, i, dataset: MIADataset, dataloader_factory: DataloaderBuilder, signal_extractor_fn
    ) -> Signal:
        """Specific signal extraction in the case of local model, with inference from the model.
        TODO Is it relevant use of both wrapper_class + which method we use (e.g. get_loss, get_logits ?)
        """

        # Dataloader
        dataloader = dataloader_factory(dataset)

        # Load model
        local_model = self.model_serializer.load(self.shadow_model_pool_infos.model_paths[i])
        wrapped_model = self.wrapper_class(local_model)

        # compute mia score for each batch separately
        batch_scores = [signal_extractor_fn(wrapped_model, batch) for batch in dataloader]

        # Concatenate batches
        return np.concatenate(batch_scores)

    def query_shadow_models_signal_on_dataset(
        self, dataset: MIADataset, dataloader_factory: DataloaderBuilder, signal_extractor_fn
    ) -> np.ndarray:
        """
        Note : On dataset/dataloader rather than batch because loading model can be time consuming.

        Returns :
            np.ndarray of shape (dataset length, signal_dimension)
        """

        shadow_signals = []
        for i in range(self.n_shadow):

            # compute mia score for each batch separately for shadow model i
            batch_scores = self._extract_shadow_signal_from_dataset(i, dataset, dataloader_factory, signal_extractor_fn)

            # Concatenate batches
            shadow_signals.append(batch_scores)

        return np.stack(shadow_signals)
