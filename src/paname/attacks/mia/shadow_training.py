# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

import random
from collections.abc import Callable
from dataclasses import dataclass
from typing import Generic, TypeVar

from paname.estimator.base import LossEstimator
from paname.io.dataset import DataloaderBuilder, MIADataset


ModelT = TypeVar("ModelT")


from typing import Generic, Protocol, TypeVar

from paname.io.dataset import MIADataset


ModelT = TypeVar("ModelT")


@dataclass
class ReferenceModelResult(Generic[ModelT]):
    model: ModelT
    indices: list[int] | None = None


class ReferenceManager(Protocol[ModelT]):
    def run(self, dataset: MIADataset, n_models: int) -> list[ReferenceModelResult[ModelT]]: ...


class ShadowTraining(Generic[ModelT]):
    def __init__(
        self,
        model_factory: Callable[[], ModelT],
        trainer: Callable[[ModelT, MIADataset], ModelT],
        split_ratio: float = 0.5,
    ) -> None:
        self.model_factory = model_factory
        self.trainer = trainer
        self.split_ratio = split_ratio

    def run(self, dataset: MIADataset, n_models: int) -> list[ReferenceModelResult[ModelT]]:
        """
        Train n_models shadow models on random subsets of the dataset.

        Args:
            dataset: The full dataset available for shadow training.
            n_models: Number of shadow models to train.

        Returns:
            A list of ReferenceModelResult, each containing the trained model and the indices used for training.
        """
        results: list[ReferenceModelResult[ModelT]] = []
        dataset_size = len(dataset)
        subset_size = int(dataset_size * self.split_ratio)

        all_indices = list(range(dataset_size))

        for _ in range(n_models):
            # 1. Split dataset
            indices = random.sample(all_indices, subset_size)

            # Create a subset dataset
            subset_dataset = dataset.select(indices)

            # 2. Initialize model
            model = self.model_factory()

            # 3. Train model
            trained_model = self.trainer(model, subset_dataset)

            results.append(ReferenceModelResult(model=trained_model, indices=indices))

        return results


class StaticReferenceManager(Generic[ModelT]):
    """
    Manager for pre-existing reference models (e.g. LLMs).
    No training is performed.
    """

    def __init__(self, models: list[ModelT]) -> None:
        self.models = models

    def run(self, dataset: MIADataset, n_models: int) -> list[ReferenceModelResult[ModelT]]:
        """
        Return the static models.

        Args:
            dataset: Ignored for static models.
            n_models: If less than available models, returns a subset.
        """
        available = len(self.models)
        if n_models > available:
            # Depending on requirement, we could error or just return what we have.
            # For now let's just use modulo or cycle reuse if needed, or just return what we have?
            # User asked for n_models, if we have fewer it's problematic if they expect n.
            # But for static models, usually n is just "use all available".
            # Let's take the minimum.
            n_models = available

        selected_models = self.models[:n_models]
        return [ReferenceModelResult(model=m, indices=None) for m in selected_models]
