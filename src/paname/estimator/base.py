# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

from abc import abstractmethod
from typing import NotRequired, Optional, Protocol, TypedDict, Union

import numpy as np
import torch


class BatchFormat(TypedDict):
    # TODO Do we want to enforce some structure to the batch ? Or is this just Any and full confidence on the user ?
    # Torch batches
    labels: Union[np.ndarray, torch.Tensor]
    inputs: NotRequired[Union[np.ndarray, torch.Tensor]]
    # Huggingface text batch specificities
    input_ids: NotRequired[torch.Tensor]
    attention_mask: NotRequired[torch.Tensor]
    # Metadata
    metadata: NotRequired[Optional[dict]]


class LossEstimator(Protocol):
    @abstractmethod
    def get_loss(self, batch: BatchFormat) -> np.ndarray:
        raise NotImplementedError
