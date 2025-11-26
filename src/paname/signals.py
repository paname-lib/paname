# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

from typing import Any, Generic, List, TypeVar

from torch.utils.data import DataLoader

from paname.estimator.base_estimator import WrappedTargetModel
from paname.estimator.modelaccess_mixins import ClosedWeightsModelMixin


# TODO is this the right approach ? To handle compatibilities between Signals / Models. Do protocols instead ?
ModelT = TypeVar("ModelT", bound="WrappedTargetModel")


class ModelAttackSignal(Generic[ModelT]):
    def __call__(self, model: ModelT, dataloader: DataLoader) -> List[Any]:
        """To factorize getting signals from models and dataloader"""
        raise NotImplementedError


class ModelLoss(ModelAttackSignal[ClosedWeightsModelMixin]):
    def __call__(self, model: ClosedWeightsModelMixin, dataloader: DataLoader) -> List[Any]:
        """Full sample loss."""
        return [loss for x, y in dataloader for loss in model.get_loss(x, y)]


class ModelLogits(ModelAttackSignal[ClosedWeightsModelMixin]):
    def __call__(self, model: ClosedWeightsModelMixin, dataloader: DataLoader) -> List[Any]:
        """Full sample logits."""
        return [logits for x, _ in dataloader for logits in model.get_logits(x)]


# TODO should we get a loss with stride for LLM ? https://huggingface.co/docs/transformers/perplexity
