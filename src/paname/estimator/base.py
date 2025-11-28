from typing import NotRequired, Optional, Protocol, TypedDict, Union

import numpy as np
import torch
from abc import abstractmethod


class BatchFormat(TypedDict):
    # TODO Do we want to enforce some structure to the batch ? Or is this just Any and full confidence on the user ?
    inputs: Union[np.ndarray, torch.Tensor]
    labels: Union[np.ndarray, torch.Tensor]
    metadata: NotRequired[Optional[dict]]
    attention_mask: NotRequired[torch.Tensor]


class LossEstimator(Protocol):
    @abstractmethod
    def get_loss(self, batch: BatchFormat) -> np.ndarray:
        raise NotImplementedError
