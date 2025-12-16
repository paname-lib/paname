from abc import ABC, abstractmethod
from collections.abc import Iterable
from typing import Any, Generic, TypeVar

from paname.estimator.base import LossEstimator


BatchT = TypeVar("BatchT")
SignalT = TypeVar("SignalT")


class SignalExtractor(ABC, Generic[BatchT, SignalT]):

    @abstractmethod
    def extract(self, estimator: Any, batch: BatchT) -> Iterable[SignalT]:
        raise NotImplementedError


class LossSignal(SignalExtractor[BatchT, float]):

    def extract(self, estimator: LossEstimator[BatchT, Any], batch: BatchT) -> Iterable[float]:
        return estimator.get_loss(batch)
